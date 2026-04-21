"""
Escalation Agent — 人工升级专家

职责：
  - 发送邮件通知 IT 团队
  - 生成友好的转接回复
  - 处理紧急安全事件（账号被盗、勒索病毒等）
"""

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from app.state import AgentState


ESCALATION_REPLIES = {
    "normal": (
        "你的问题需要 IT 同事协助处理。\n"
        "已通知 IT 团队，他们会在 10 分钟内联系你。\n"
        "如果紧急，请直接拨打 IT 热线: 8888"
    ),
    "no_notify": (
        "你的问题需要人工协助处理。\n"
        "请直接拨打 IT 热线: 8888\n"
        "或发邮件至 IT 支持团队，我们会尽快跟进。"
    ),
    "security": (
        "⚠️ 检测到可能的安全事件，已紧急通知 IT 安全团队。\n"
        "请立即：\n"
        "1. 断开网络连接\n"
        "2. 拨打安全热线: 8888（转安全组）\n"
        "3. 不要关机，保留现场\n"
        "IT 安全团队会在 5 分钟内联系你。"
    ),
}


def _get_last_user_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def build_escalation_agent(notify_tools: list | None = None):
    """构建人工升级专职 Agent"""

    async def escalate(state: AgentState) -> dict:
        user_message = _get_last_user_message(state)
        user_id      = state.get("user_id", "unknown")

        # 判断是否为安全事件
        security_keywords = ["中毒", "黑客", "勒索", "被盗", "数据泄露", "ransomware"]
        is_security = any(kw in user_message for kw in security_keywords)

        email_ok = False
        if notify_tools:
            try:
                result = await notify_tools[0].ainvoke({
                    "user_message": user_message,
                    "user_id": user_id,
                    "caller_id": "AGENT",
                })
                email_ok = str(result).startswith("✅")
                print(f"📧 EscalationAgent | 邮件{'成功' if email_ok else '失败'}")
            except Exception as e:
                print(f"⚠️ EscalationAgent | 邮件通知失败: {e}")

        if is_security:
            reply = ESCALATION_REPLIES["security"]
        elif email_ok:
            reply = ESCALATION_REPLIES["normal"]
        else:
            reply = ESCALATION_REPLIES["no_notify"]

        return {
            "messages": [AIMessage(content=reply)],
            "needs_human": True,
        }

    graph = StateGraph(AgentState)
    graph.add_node("escalate", escalate)
    graph.set_entry_point("escalate")
    graph.add_edge("escalate", END)
    return graph.compile()
