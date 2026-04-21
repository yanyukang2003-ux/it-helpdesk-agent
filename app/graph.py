"""
Multi-Agent 主图 — Planner-Generator-Evaluator (PGE) 架构

结构:
  load_memory → classify_intent → [Supervisor 路由]
                                      ├── PGE 流程（knowledge_qa）
                                      │     Planner → Generator → Evaluator
                                      │                   ↑              |
                                      │                   | (score<0.7 & iter<MAX)
                                      │                   └──────────────┘
                                      │                                  | (accept)
                                      ├── OpsAgent（工单+密码）
                                      └── EscalationAgent（转人工）
                                  → save_memory → END

PGE 反思循环：
  - Planner 制定执行方案
  - Generator 执行方案生成回答
  - Evaluator 打分（0~1），score < 0.7 且未超最大迭代次数时反馈给 Generator 重新生成
  - 超过 MAX_ITERATIONS 或 score >= 0.7 时接受答案，进入 save_memory
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.state import AgentState
from app.config import config
from app.nodes import make_nodes
from app.agents.planner import build_planner_agent
from app.agents.generator import build_generator_agent
from app.agents.evaluator import build_evaluator_agent
from app.agents.ops_agent import build_ops_agent
from app.agents.escalation_agent import build_escalation_agent


# ==================================================
# Supervisor 路由逻辑
# ==================================================

def _route_intent(state: AgentState) -> str:
    """
    Supervisor：根据意图决定路由。
    knowledge_qa → PGE 流程
    ticket/password → OpsAgent
    其他 → EscalationAgent
    """
    intent = state.get("intent", "escalate")

    if intent == "knowledge_qa":
        return "planner"

    if intent in ("ticket_query", "ticket_create", "password_reset"):
        return "ops_agent"

    return "escalation_agent"


# ==================================================
# Evaluator 后的路由：接受 or 重新生成
# ==================================================

def _route_after_eval(state: AgentState) -> str:
    """
    Evaluator 完成后：
    - score >= 0.7 或 iteration >= MAX_ITERATIONS → 接受，进入 save_memory
    - 否则 → 重新 generate（feedback 已写入 state）
    """
    score     = state.get("eval_score", 1.0)
    iteration = state.get("iteration", 0)
    max_iter  = config.MAX_ITERATIONS

    if score >= 0.7 or iteration >= max_iter:
        print(f"✅ PGE | 接受答案（score={score:.3f}, iter={iteration}）")
        return "save_memory"
    else:
        print(f"🔄 PGE | 重新生成（score={score:.3f}, iter={iteration}/{max_iter}）")
        return "generator"


# ==================================================
# 构建 Multi-Agent 主图（PGE 架构）
# ==================================================

def build_graph(tools: list, with_memory: bool = True):
    """
    构建 PGE Multi-Agent 调度图。

    Args:
        tools:       MCP 工具列表（由调用方注入）
        with_memory: 是否启用跨轮对话记忆
    """
    # 公共节点（memory、intent 分类）
    shared_nodes = make_nodes(tools)

    # PGE 三个专职 Agent
    planner_agent   = build_planner_agent()
    generator_agent = build_generator_agent(tools)
    evaluator_agent = build_evaluator_agent()

    # 其他专职 Agent
    notify_tools     = [t for t in tools if t.name == "notify_it_team"]
    ops_agent        = build_ops_agent(tools)
    escalation_agent = build_escalation_agent(notify_tools)

    # ---- 主图组装 ----
    graph = StateGraph(AgentState)

    # 公共节点
    graph.add_node("load_memory",      shared_nodes["load_memory"])
    graph.add_node("classify",         shared_nodes["classify_intent"])
    graph.add_node("save_memory",      shared_nodes["save_memory"])

    # PGE 节点
    graph.add_node("planner",   planner_agent)
    graph.add_node("generator", generator_agent)
    graph.add_node("evaluator", evaluator_agent)

    # 其他 Agent 节点
    graph.add_node("ops_agent",        ops_agent)
    graph.add_node("escalation_agent", escalation_agent)

    # ---- 边 ----
    graph.set_entry_point("load_memory")
    graph.add_edge("load_memory", "classify")

    # Supervisor 路由
    graph.add_conditional_edges(
        "classify",
        _route_intent,
        {
            "planner":          "planner",
            "ops_agent":        "ops_agent",
            "escalation_agent": "escalation_agent",
        },
    )

    # PGE 流程内部边
    graph.add_edge("planner",   "generator")
    graph.add_edge("generator", "evaluator")

    # Evaluator → 接受 or 重试
    graph.add_conditional_edges(
        "evaluator",
        _route_after_eval,
        {
            "save_memory": "save_memory",
            "generator":   "generator",   # 带 feedback 重新生成
        },
    )

    # 非 PGE 路径统一进入 save_memory
    graph.add_edge("ops_agent",        "save_memory")
    graph.add_edge("escalation_agent", "save_memory")
    graph.add_edge("save_memory",      END)

    checkpointer = MemorySaver() if with_memory else None
    return graph.compile(checkpointer=checkpointer)
