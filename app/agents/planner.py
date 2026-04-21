"""
Planner Agent — 执行方案规划专家

职责：
  - 分析用户意图和问题
  - 制定结构化执行方案（JSON）
  - 明确质量标准供 Evaluator 打分

输出格式（JSON 字符串）：
{
  "approach": "回答策略简述",
  "tools_needed": ["工具名称列表"],
  "key_requirements": ["必须满足的要点"],
  "quality_criteria": ["评判标准"]
}
"""

import json
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.config import config


PLANNER_SYSTEM_PROMPT = """你是 IT 帮助台的任务规划专家。
你的职责是分析用户问题，制定一个结构化的执行方案，供 Generator 执行、Evaluator 评判。

根据用户问题和意图，输出一个 JSON 执行方案，包含以下字段：
- approach: 简述如何回答这个问题（1-2句话）
- tools_needed: 需要调用的工具列表（knowledge_qa/query_ticket/create_ticket/reset_password/notify_it_team，若无工具需求则为空列表）
- key_requirements: 回答必须满足的要点（2-4条）
- quality_criteria: Evaluator 评判时应检查的标准（2-3条）

只输出 JSON，不要其他内容。"""


def _get_last_user_message(state: AgentState) -> str:
    from langchain_core.messages import HumanMessage as HM
    for msg in reversed(state["messages"]):
        if isinstance(msg, HM) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def build_planner_agent():
    """构建规划专职 Agent"""

    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0)

    async def plan(state: AgentState) -> dict:
        question = _get_last_user_message(state)
        intent   = state.get("intent", "knowledge_qa")
        feedback = state.get("eval_feedback", "")

        user_prompt = f"用户问题: {question}\n意图类别: {intent}"
        if feedback:
            user_prompt += f"\n\n上次回答的改进反馈: {feedback}\n请在方案中体现改进要求。"

        resp = await llm.ainvoke([
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

        # 尝试解析 JSON，失败则使用默认方案
        try:
            raw = resp.content.strip()
            # 移除可能的 markdown 代码块
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            plan_dict = json.loads(raw)
        except Exception:
            plan_dict = {
                "approach": f"直接回答用户关于 {intent} 的问题",
                "tools_needed": [],
                "key_requirements": ["准确回答", "简洁清晰", "基于知识库"],
                "quality_criteria": ["答案与问题相关", "不编造信息"],
            }

        plan_str = json.dumps(plan_dict, ensure_ascii=False, indent=2)
        sep = "─" * 52
        print(f"\n{sep}")
        print(f"▶ Planner → Generator  传递内容")
        print(sep)
        print(plan_str)
        print(sep)
        return {"plan": plan_str}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.set_entry_point("plan")
    graph.add_edge("plan", END)
    return graph.compile()
