"""
Generator Agent — 回答生成专家

职责：
  - 根据 Planner 的方案执行具体操作
  - 调用 RAG / 工具 生成回答
  - 在 Evaluator 反馈后改进回答

这是 PGE 循环的核心执行节点。
"""

import json
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.config import config
from app.rag import retrieve_with_confidence
from app.prompts import KNOWLEDGE_QA_PROMPT


GENERATOR_SYSTEM_PROMPT = """你是 IT 帮助台回答生成专家。
严格按照执行方案回答用户问题，不超出方案范围。

核心原则：
1. 【聚焦】只回答用户明确问到的问题，不扩展
2. 【忠实】只使用检索到的信息，不编造
3. 【直接】第一句就是答案，无需寒暄
4. 【改进】若有上次评估反馈，必须针对性改进"""


def _get_last_user_message(state: AgentState) -> str:
    from langchain_core.messages import HumanMessage as HM
    for msg in reversed(state["messages"]):
        if isinstance(msg, HM) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def build_generator_agent(tools: list):
    """构建回答生成专职 Agent"""

    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0.1)

    async def generate(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        intent   = state.get("intent", "knowledge_qa")
        feedback = state.get("eval_feedback", "")
        iteration = state.get("iteration", 0)

        # 解析 Planner 方案
        plan_str = state.get("plan", "{}")
        try:
            plan = json.loads(plan_str)
        except Exception:
            plan = {}

        approach      = plan.get("approach", "")
        key_reqs      = plan.get("key_requirements", [])

        sep = "─" * 52
        print(f"\n{sep}")
        print(f"▶ Generator 第 {iteration + 1} 次执行  （← 接收自 {'Evaluator 反馈' if feedback else 'Planner 方案'}）")
        print(sep)

        # 构建系统 prompt
        sys_parts = [GENERATOR_SYSTEM_PROMPT]
        if approach:
            sys_parts.append(f"\n执行方案: {approach}")
        if key_reqs:
            sys_parts.append("必须满足: " + "; ".join(key_reqs))
        if feedback:
            sys_parts.append(f"\n⚠️ 上次评估反馈（必须改进）: {feedback}")

        # RAG 检索，生成回答
        context, confidence = retrieve_with_confidence(question)
        prompt = KNOWLEDGE_QA_PROMPT.format(context=context)
        sys_parts.append("\n" + prompt)
        full_sys = "\n".join(sys_parts)
        print(f"[System Prompt]\n{full_sys}")
        print(f"\n[User]\n{question}")
        resp = await llm.ainvoke([
            SystemMessage(content=full_sys),
            HumanMessage(content=question),
        ])
        print(f"\n▶ Generator → Evaluator  传递内容")
        print(sep)
        print(f"[回答]\n{resp.content}")
        print(sep)
        return {
            "messages": [AIMessage(content=resp.content)],
            "retrieved_context": context,
            "confidence": confidence,
            "iteration": iteration + 1,
        }

    graph = StateGraph(AgentState)
    graph.add_node("generate", generate)
    graph.set_entry_point("generate")
    graph.add_edge("generate", END)
    return graph.compile()
