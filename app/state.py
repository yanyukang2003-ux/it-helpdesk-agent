"""
Agent 状态定义
LangGraph 的核心概念：所有节点共享并更新同一个状态对象
"""

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """Agent 的全局状态"""

    # 对话消息历史（短期记忆）
    # add_messages 注解让 LangGraph 自动追加新消息，而非覆盖
    messages: Annotated[list[BaseMessage], add_messages]

    # 意图分类结果
    # 可选值: knowledge_qa / ticket_query / ticket_create / password_reset / escalate
    intent: str

    # RAG 检索到的知识库上下文
    retrieved_context: str

    # 工单相关信息
    ticket_info: dict

    # 当前用户信息（从企业 SSO 或请求参数获取）
    user_id: str
    user_name: str
    user_department: str

    # 是否需要人工介入
    needs_human: bool

    # 回答置信度，低于阈值会自动转人工
    confidence: float

    # 长期记忆：用户画像（从文件加载，注入到每次对话上下文）
    user_profile_context: str

    # ==================================================
    # PGE (Planner-Generator-Evaluator) 字段
    # ==================================================

    # Planner 输出的执行方案（JSON 字符串）
    plan: str

    # Evaluator 的评分（0.0~1.0）和改进反馈
    eval_score: float
    eval_feedback: str
    eval_dimensions: dict   # 四维明细：{relevance, faithfulness, completeness, conciseness}

    # 当前 Generator 已执行的迭代次数（防止无限循环）
    iteration: int
