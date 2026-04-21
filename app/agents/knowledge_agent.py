"""
Knowledge Agent — RAG 知识库问答专家

职责：
  - 从向量数据库检索相关知识
  - 只基于检索结果回答，不编造
  - 置信度不足时标记需要升级（由 Supervisor 决定是否转人工）

独立于其他 Agent，可单独测试：
  agent = build_knowledge_agent()
  result = agent.invoke({...})
"""

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.rag import retrieve_with_confidence
from app.config import config
from app.prompts import KNOWLEDGE_QA_PROMPT


KNOWLEDGE_AGENT_PROMPT = """你是 IT 帮助台知识库问答专家，专注于从知识库中检索并回答 IT 技术问题。

你的能力边界：
  ✅ 回答知识库覆盖的 IT 问题（VPN、WiFi、邮箱等）
  ❌ 不处理工单操作、密码重置、人工转接

回答原则：
  1. 严格聚焦：只回答用户明确问到的那一个问题
  2. 忠实原文：只使用检索到的信息，不补充、不推断
  3. 直接开头：第一句就是答案，不要"您好"等无效开头
  4. 若无相关信息：直接说明，不要编造"""


def _get_last_user_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def build_knowledge_agent():
    """构建知识库问答专职 Agent（独立可编译子图）"""

    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0.1)

    def retrieve_and_answer(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        context, confidence = retrieve_with_confidence(question)

        print(f"📚 KnowledgeAgent | 置信度: {confidence:.3f}")

        prompt = KNOWLEDGE_QA_PROMPT.format(context=context)
        response = llm.invoke([
            SystemMessage(content=KNOWLEDGE_AGENT_PROMPT + "\n\n" + prompt),
            HumanMessage(content=question),
        ])
        return {
            "messages": [AIMessage(content=response.content)],
            "retrieved_context": context,
            "confidence": confidence,
        }

    graph = StateGraph(AgentState)
    graph.add_node("retrieve_and_answer", retrieve_and_answer)
    graph.set_entry_point("retrieve_and_answer")
    graph.add_edge("retrieve_and_answer", END)
    return graph.compile()
