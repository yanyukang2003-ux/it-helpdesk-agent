"""
节点定义模块
MCP 工具是异步的，所有调用工具的节点都是 async 函数
tools 由外部（MCP 客户端）注入，节点本身不依赖具体实现
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.config import config
from app.rag import retrieve_with_confidence
from app.memory import (
    load_user_profile,
    save_user_profile,
    update_issue_history,
    format_profile_for_prompt,
    maybe_compress_messages,
    save_session_summary,
)
from app.sanitize import redact, check_injection
from app.validators import validate_tool_args
from app.prompts import (
    INTENT_CLASSIFIER_PROMPT,
    KNOWLEDGE_QA_PROMPT,
    TICKET_QUERY_PROMPT,
    TICKET_CREATE_PROMPT,
    PASSWORD_RESET_PROMPT,
    SUMMARIZE_TOOL_RESULT_PROMPT,
)


# --------------------------------------------------
# LLM 实例
# --------------------------------------------------
router_llm = ChatOpenAI(model=config.ROUTER_MODEL, temperature=0)
answer_llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0.1)


# ==================================================
# 辅助函数
# ==================================================

def _get_last_user_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def _extract_text(result) -> str:
    """统一处理 MCP 工具返回值：纯字符串直接返回，内容块列表则提取文本"""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return " ".join(
            item.get("text", "") for item in result if isinstance(item, dict)
        )
    return str(result)


async def _execute_tool_calls_async(response, tool_map: dict, state: dict | None = None) -> list[str]:
    """异步执行 LLM 返回的工具调用，含 Schema 校验、Policy Gate、输出脱敏"""
    results = []
    if not response.tool_calls:
        return results

    caller_id = (state or {}).get("user_id", "unknown")
    caller_role = _get_user_role(caller_id)

    for call in response.tool_calls:
        tool_name = call["name"]
        args = call["args"]

        # 层 1：Schema 校验
        schema_error = validate_tool_args(tool_name, args)
        if schema_error:
            print(f"🚫 Schema 校验拦截 [{tool_name}]: {schema_error}")
            results.append(f"参数校验未通过，无法执行操作。")
            continue

        # 层 2：Policy Gate（硬规则，不依赖 LLM）
        policy_error = _policy_check(tool_name, args, caller_id, caller_role)
        if policy_error:
            print(f"🚫 Policy Gate 拦截 [{tool_name}]: {policy_error}")
            results.append(f"权限不足，无法执行该操作。")
            continue

        # 层 3：执行工具
        tool_fn = tool_map.get(tool_name)
        if tool_fn:
            try:
                raw = await tool_fn.ainvoke(args)
                # 层 4：输出脱敏
                results.append(redact(_extract_text(raw)))
            except Exception as e:
                results.append(f"工具 {tool_name} 调用失败: {str(e)}")
        else:
            results.append(f"未知工具: {tool_name}")
    return results


def _get_user_role(user_id: str) -> str:
    """简单角色判断（生产环境接 SSO/LDAP）"""
    if user_id.startswith("ADM"):
        return "admin"
    if user_id.startswith("IT"):
        return "it_staff"
    return "user"


def _policy_check(tool_name: str, args: dict, caller_id: str, caller_role: str) -> str | None:
    """Policy Gate：硬规则策略检查，返回 None 表示通过，返回字符串表示拦截原因"""
    if tool_name == "reset_password":
        target = args.get("user_id", "")
        if target != caller_id and caller_role not in ("it_staff", "admin"):
            return f"普通用户只能重置自己的密码，不能重置 {target}"

    if tool_name == "create_ticket":
        if args.get("priority") == "紧急" and caller_role not in ("it_staff", "admin"):
            return "普通用户不能创建紧急优先级工单"

    if tool_name == "notify_it_team":
        if caller_role == "user" and args.get("caller_id", caller_id) != "AGENT":
            # 只允许系统账号 AGENT 或 IT 以上角色直接触发邮件通知
            return "普通用户无权直接触发邮件通知"

    return None


async def _summarize_with_llm_async(question: str, tool_result: str) -> str:
    prompt = SUMMARIZE_TOOL_RESULT_PROMPT.format(
        question=question,
        tool_result=tool_result,
    )
    try:
        response = await answer_llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=question),
        ])
        return response.content
    except Exception as e:
        print(f"⚠️ LLM 总结失败，返回原始工具结果: {e}")
        return tool_result


# ==================================================
# 节点工厂：接收 MCP tools 列表，返回所有节点函数
# ==================================================

def make_nodes(tools: list):
    tool_map = {t.name: t for t in tools}

    ticket_tools = [t for t in tools if t.name in ("query_ticket", "query_my_tickets")]
    create_tools  = [t for t in tools if t.name == "create_ticket"]
    password_tools = [t for t in tools if t.name == "reset_password"]
    notify_tools  = [t for t in tools if t.name == "notify_it_team"]

    # ------------------------------------------------
    # 节点 0: 加载长期记忆（图的入口前置节点）
    # ------------------------------------------------
    async def load_memory(state: AgentState) -> dict:
        user_id = state.get("user_id", "anonymous")
        profile = load_user_profile(user_id)
        profile_context = format_profile_for_prompt(profile)
        if profile_context:
            print(f"🧠 已加载用户长期记忆: {user_id}")

        # 摘要压缩：消息过长时压缩旧消息
        compressed = await maybe_compress_messages(state["messages"], user_id)
        return {
            "messages": compressed,
            "user_profile_context": profile_context,
        }

    # ------------------------------------------------
    # 节点 1: 意图分类（无工具调用，保持同步）
    # ------------------------------------------------
    def classify_intent(state: AgentState) -> dict:
        last_message = _get_last_user_message(state)

        # Prompt Injection 检测：命中则直接拒绝，不进入 LLM
        hit = check_injection(last_message)
        if hit:
            print(f"🚫 Prompt Injection 检测命中: {hit}")
            return {
                "intent": "escalate",
                "messages": [AIMessage(content="抱歉，您的输入包含不被允许的内容，已记录并转交人工处理。")],
            }

        response = router_llm.invoke([
            SystemMessage(content=INTENT_CLASSIFIER_PROMPT),
            HumanMessage(content=last_message),
        ])
        intent = response.content.strip().lower().replace('"', "").replace("'", "")
        valid_intents = {"knowledge_qa", "ticket_query", "ticket_create", "password_reset", "escalate"}
        if intent not in valid_intents:
            print(f"⚠️ 意图分类结果无效: '{intent}'，降级为 escalate")
            intent = "escalate"
        print(f"📌 意图分类: {intent}")
        return {"intent": intent}

    # ------------------------------------------------
    # 节点 7: 保存长期记忆（各业务节点结束后调用）
    # ------------------------------------------------
    async def save_memory(state: AgentState) -> dict:
        user_id = state.get("user_id", "anonymous")
        intent = state.get("intent", "")
        if user_id == "anonymous" or not intent:
            return {}

        # 更新意图统计
        profile = load_user_profile(user_id)
        profile = update_issue_history(profile, intent)
        save_user_profile(profile)

        # 滚动压缩：每次会话结束都保存摘要
        await save_session_summary(state["messages"], user_id, intent)

        return {}

    # ------------------------------------------------
    # 节点 2: 知识库问答（无工具调用，保持同步）
    # ------------------------------------------------
    def knowledge_qa(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        context, confidence = retrieve_with_confidence(question)
        prompt = KNOWLEDGE_QA_PROMPT.format(context=context)

        # 将用户画像注入对话上下文
        messages = list(state["messages"])
        profile_context = state.get("user_profile_context", "")
        if profile_context:
            messages = [SystemMessage(content=f"[用户背景信息]\n{profile_context}")] + messages

        response = answer_llm.invoke([
            SystemMessage(content=prompt),
            *messages[:-1],   # 历史消息（不含最新一条，避免重复）
            HumanMessage(content=question),
        ])
        print(f"📚 知识库问答 | 置信度: {confidence}")
        return {
            "messages": [AIMessage(content=response.content)],
            "retrieved_context": context,
            "confidence": confidence,
        }

    # ------------------------------------------------
    # 节点 3: 工单查询（async，调用 MCP 工具）
    # ------------------------------------------------
    async def handle_ticket_query(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        user_id = state.get("user_id", "unknown")
        llm_with_tools = answer_llm.bind_tools(ticket_tools)
        prompt = TICKET_QUERY_PROMPT.format(user_id=user_id)
        response = await llm_with_tools.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=question),
        ])
        results = await _execute_tool_calls_async(response, tool_map, state)
        if results:
            summary = await _summarize_with_llm_async(question, "\n".join(results))
            return {"messages": [AIMessage(content=summary)]}
        return {"messages": [response]}

    # ------------------------------------------------
    # 节点 4: 创建工单（async，调用 MCP 工具）
    # ------------------------------------------------
    async def handle_ticket_create(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        llm_with_tools = answer_llm.bind_tools(create_tools)
        response = await llm_with_tools.ainvoke([
            SystemMessage(content=TICKET_CREATE_PROMPT),
            HumanMessage(content=question),
        ])
        results = await _execute_tool_calls_async(response, tool_map, state)
        if results:
            summary = await _summarize_with_llm_async(question, "\n".join(results))
            return {"messages": [AIMessage(content=summary)]}
        return {"messages": [response]}

    # ------------------------------------------------
    # 节点 5: 密码重置（async，调用 MCP 工具）
    # ------------------------------------------------
    async def handle_password_reset(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        user_id = state.get("user_id", "unknown")
        llm_with_tools = answer_llm.bind_tools(password_tools)
        prompt = PASSWORD_RESET_PROMPT.format(user_id=user_id)
        response = await llm_with_tools.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=question),
        ])
        results = await _execute_tool_calls_async(response, tool_map, state)
        if results:
            return {"messages": [AIMessage(content=results[0])]}
        return {"messages": [response]}

    # ------------------------------------------------
    # 节点 6: 转人工（async，调用 MCP 工具）
    # ------------------------------------------------
    async def escalate_to_human(state: AgentState) -> dict:
        print("🔀 转接人工客服")
        user_message = _get_last_user_message(state)
        user_id = state.get("user_id", "unknown")

        email_ok = False
        if notify_tools:
            try:
                email_result = await notify_tools[0].ainvoke({
                    "user_message": user_message,
                    "user_id": user_id,
                    "caller_id": "AGENT",
                })
                result_text = _extract_text(email_result)
                email_ok = result_text.startswith("✅")
                print(f"📧 {result_text}")
            except Exception as e:
                print(f"⚠️ 邮件通知失败: {e}")
        else:
            print("⚠️ notify_it_team 工具不可用，邮件未发送")

        if email_ok:
            reply = (
                "我理解你的问题可能需要更专业的支持。\n"
                "我已经帮你转接至人工客服，IT 同事会在 10 分钟内联系你。\n"
                "你的排队号是 Q-042，请耐心等待。\n\n"
                "如果是紧急问题，也可以直接拨打 IT 热线: 8888"
            )
        else:
            reply = (
                "你的问题需要人工协助处理。\n"
                "系统通知暂时不可用，请直接拨打 IT 热线: 8888\n"
                "或发送邮件至 IT 支持团队，我们会尽快跟进。"
            )

        return {
            "messages": [AIMessage(content=reply)],
            "needs_human": True,
        }

    return {
        "load_memory": load_memory,
        "classify_intent": classify_intent,
        "knowledge_qa": knowledge_qa,
        "handle_ticket_query": handle_ticket_query,
        "handle_ticket_create": handle_ticket_create,
        "handle_password_reset": handle_password_reset,
        "escalate_to_human": escalate_to_human,
        "save_memory": save_memory,
    }
