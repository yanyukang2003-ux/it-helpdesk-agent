"""
Evaluator Agent — 质量评估专家

职责：
  - 用 LLM-as-Judge 评估 Generator 的输出质量
  - 输出 eval_score (0.0~1.0) 和 eval_feedback
  - 决定是接受当前答案还是触发重新生成

评分维度：
  1. 相关性（0.4）：答案是否直接回答了问题
  2. 忠实性（0.3）：是否只使用了知识库/工具的信息
  3. 完整性（0.2）：是否覆盖了方案中的关键要点
  4. 简洁性（0.1）：是否没有无关内容

阈值：score >= 0.7 接受，否则反馈改进
最大重试次数：由 config.MAX_ITERATIONS 控制（默认 2）
"""

import json
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.state import AgentState
from app.config import config


EVALUATOR_SYSTEM_PROMPT = """你是 IT 帮助台回答质量评估专家。
你需要评估 AI 助手的回答质量，并给出分数和改进建议。

评估维度（满分 1.0）：
1. 相关性（权重 0.4）：回答是否直接、精确地回答了用户的问题
2. 忠实性（权重 0.3）：回答是否只基于提供的信息，无编造
3. 完整性（权重 0.2）：是否覆盖了执行方案中的关键要点
4. 简洁性（权重 0.1）：是否简洁无废话，无无关内容

请输出 JSON，格式如下：
{
  "score": 0.85,
  "relevance": 0.9,
  "faithfulness": 0.8,
  "completeness": 0.9,
  "conciseness": 0.8,
  "feedback": "改进建议（如果分数 < 0.7 则必须提供具体改进方向）",
  "accept": true
}

只输出 JSON，不要其他内容。"""


def _get_last_ai_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) or (hasattr(msg, "type") and msg.type == "ai"):
            return msg.content
    return ""


def _get_last_user_message(state: AgentState) -> str:
    from langchain_core.messages import HumanMessage as HM
    for msg in reversed(state["messages"]):
        if isinstance(msg, HM) or (hasattr(msg, "type") and msg.type == "human"):
            return msg.content
    return ""


def build_evaluator_agent():
    """构建质量评估专职 Agent"""

    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0)

    async def evaluate(state: AgentState) -> dict:
        question  = _get_last_user_message(state)
        answer    = _get_last_ai_message(state)
        plan_str  = state.get("plan", "{}")
        iteration = state.get("iteration", 1)

        try:
            plan = json.loads(plan_str)
        except Exception:
            plan = {}

        key_reqs     = plan.get("key_requirements", [])
        quality_crit = plan.get("quality_criteria", [])

        eval_input = (
            f"用户问题: {question}\n\n"
            f"执行方案关键要点: {'; '.join(key_reqs)}\n"
            f"质量标准: {'; '.join(quality_crit)}\n\n"
            f"AI 回答:\n{answer}"
        )

        sep = "─" * 52
        print(f"\n{sep}")
        print(f"▶ Evaluator 评估  （← 接收自 Generator）")
        print(sep)
        print(f"[评估输入]\n{eval_input}")
        print(sep)

        resp = await llm.ainvoke([
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=eval_input),
        ])

        # 解析评分
        try:
            raw = resp.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            result = json.loads(raw)
            score       = float(result.get("score", 0.5))
            feedback    = result.get("feedback", "")
            accept      = result.get("accept", score >= 0.7)
            dimensions  = {
                "relevance":    result.get("relevance"),
                "faithfulness": result.get("faithfulness"),
                "completeness": result.get("completeness"),
                "conciseness":  result.get("conciseness"),
            }
        except Exception:
            score      = 0.5
            feedback   = "评估解析失败，保留当前答案"
            accept     = True
            dimensions = {}

        # 超过最大迭代次数时强制接受
        max_iter = getattr(config, "MAX_ITERATIONS", 2)
        if iteration >= max_iter:
            accept = True
            if not accept:
                feedback = ""

        print(f"▶ Evaluator → {'save_memory' if (score >= 0.7 or iteration >= max_iter) else 'Generator'}  传递内容")
        print(sep)
        print(json.dumps({
            "score":        round(score, 3),
            "relevance":    dimensions.get("relevance"),
            "faithfulness": dimensions.get("faithfulness"),
            "completeness": dimensions.get("completeness"),
            "conciseness":  dimensions.get("conciseness"),
            "accept":       accept,
            "feedback":     feedback if not accept else "",
        }, ensure_ascii=False, indent=2))
        print(sep)

        return {
            "eval_score":      score,
            "eval_feedback":   feedback if not accept else "",
            "eval_dimensions": dimensions,
        }

    graph = StateGraph(AgentState)
    graph.add_node("evaluate", evaluate)
    graph.set_entry_point("evaluate")
    graph.add_edge("evaluate", END)
    return graph.compile()
