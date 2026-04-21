"""
Ops Agent — 工单与密码操作专家

职责：
  - 查询/创建工单（ticket_query, ticket_create）
  - 重置密码（password_reset）
  - 所有操作经过 Schema 校验和 Policy Gate

独立于其他 Agent，可单独测试：
  agent = build_ops_agent(tools=ALL_TOOLS)
  result = await agent.ainvoke({...})
"""

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.config import config
from app.prompts import (
    TICKET_QUERY_PROMPT,
    TICKET_CREATE_PROMPT,
    PASSWORD_RESET_PROMPT,
    SUMMARIZE_TOOL_RESULT_PROMPT,
)
from app.sanitize import redact
from app.validators import validate_tool_args


OPS_AGENT_PROMPT = """你是 IT 帮助台运营操作专家，专注于工单管理和账号操作。

你的能力边界：
  ✅ 查询工单状态、创建新工单
  ✅ 重置系统密码（仅限用户本人账号）
  ❌ 不回答知识库问题、不处理人工转接"""


def _get_last_user_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def _get_user_role(user_id: str) -> str:
    if user_id.startswith("ADM"):
        return "admin"
    if user_id.startswith("IT"):
        return "it_staff"
    return "user"


def _policy_check(tool_name: str, args: dict, caller_id: str, caller_role: str) -> str | None:
    if tool_name == "reset_password":
        target = args.get("user_id", "")
        if target != caller_id and caller_role not in ("it_staff", "admin"):
            return f"普通用户只能重置自己的密码，不能重置 {target}"
    if tool_name == "create_ticket":
        if args.get("priority") == "紧急" and caller_role not in ("it_staff", "admin"):
            return "普通用户不能创建紧急优先级工单"
    return None


def _extract_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return " ".join(item.get("text", "") for item in result if isinstance(item, dict))
    return str(result)


def build_ops_agent(tools: list):
    """构建工单与密码操作专职 Agent"""

    tool_map = {t.name: t for t in tools}
    ticket_tools   = [t for t in tools if t.name in ("query_ticket", "query_my_tickets")]
    create_tools   = [t for t in tools if t.name == "create_ticket"]
    password_tools = [t for t in tools if t.name == "reset_password"]

    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0)

    async def _execute(response, state: dict) -> list[str]:
        results = []
        if not response.tool_calls:
            return results
        caller_id   = state.get("user_id", "unknown")
        caller_role = _get_user_role(caller_id)
        for call in response.tool_calls:
            tool_name, args = call["name"], call["args"]
            schema_error = validate_tool_args(tool_name, args)
            if schema_error:
                results.append(f"参数校验未通过，无法执行操作。")
                continue
            policy_error = _policy_check(tool_name, args, caller_id, caller_role)
            if policy_error:
                results.append(f"权限不足，无法执行该操作。")
                continue
            tool_fn = tool_map.get(tool_name)
            if tool_fn:
                try:
                    raw = await tool_fn.ainvoke(args)
                    results.append(redact(_extract_text(raw)))
                except Exception as e:
                    results.append(f"工具 {tool_name} 调用失败: {e}")
        return results

    # ---- ticket_query ----
    async def handle_ticket_query(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        user_id  = state.get("user_id", "unknown")
        bound    = llm.bind_tools(ticket_tools)
        resp     = await bound.ainvoke([
            SystemMessage(content=OPS_AGENT_PROMPT + "\n\n" + TICKET_QUERY_PROMPT.format(user_id=user_id)),
            HumanMessage(content=question),
        ])
        results = await _execute(resp, state)
        if results:
            summary_prompt = SUMMARIZE_TOOL_RESULT_PROMPT.format(
                question=question, tool_result="\n".join(results)
            )
            summary = await llm.ainvoke([
                SystemMessage(content=summary_prompt),
                HumanMessage(content=question),
            ])
            return {"messages": [AIMessage(content=summary.content)]}
        return {"messages": [resp]}

    # ---- ticket_create ----
    async def handle_ticket_create(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        bound    = llm.bind_tools(create_tools)
        resp     = await bound.ainvoke([
            SystemMessage(content=OPS_AGENT_PROMPT + "\n\n" + TICKET_CREATE_PROMPT),
            HumanMessage(content=question),
        ])
        results = await _execute(resp, state)
        if results:
            summary = await llm.ainvoke([
                SystemMessage(content=SUMMARIZE_TOOL_RESULT_PROMPT.format(
                    question=question, tool_result="\n".join(results)
                )),
                HumanMessage(content=question),
            ])
            return {"messages": [AIMessage(content=summary.content)]}
        return {"messages": [resp]}

    # ---- password_reset ----
    async def handle_password_reset(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        user_id  = state.get("user_id", "unknown")
        bound    = llm.bind_tools(password_tools)
        resp     = await bound.ainvoke([
            SystemMessage(content=OPS_AGENT_PROMPT + "\n\n" + PASSWORD_RESET_PROMPT.format(user_id=user_id)),
            HumanMessage(content=question),
        ])
        results = await _execute(resp, state)
        if results:
            return {"messages": [AIMessage(content=results[0])]}
        return {"messages": [resp]}

    # ---- 路由函数：根据 intent 选择具体操作节点 ----
    def route_ops(state: AgentState) -> str:
        intent = state.get("intent", "")
        if intent == "ticket_query":
            return "ticket_query"
        elif intent == "ticket_create":
            return "ticket_create"
        else:
            return "password_reset"

    graph = StateGraph(AgentState)
    graph.add_node("ticket_query",    handle_ticket_query)
    graph.add_node("ticket_create",   handle_ticket_create)
    graph.add_node("password_reset",  handle_password_reset)

    graph.set_conditional_entry_point(
        route_ops,
        {
            "ticket_query":   "ticket_query",
            "ticket_create":  "ticket_create",
            "password_reset": "password_reset",
        }
    )
    graph.add_edge("ticket_query",   END)
    graph.add_edge("ticket_create",  END)
    graph.add_edge("password_reset", END)

    return graph.compile()
