"""
配置管理模块
从 .env 文件或环境变量中读取配置
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """全局配置"""

    # LLM 模型
    ROUTER_MODEL: str = os.getenv("ROUTER_MODEL", "gpt-4o-mini")
    ANSWER_MODEL: str = os.getenv("ANSWER_MODEL", "gpt-4o")

    # 向量数据库
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    KNOWLEDGE_BASE_DIR: str = os.getenv("KNOWLEDGE_BASE_DIR", "./knowledge_base")

    # RAG 参数
    CHUNK_SIZE: int = 300       # 从 500 缩小到 300：chunk 更小，检索更精准，减少无关内容
    CHUNK_OVERLAP: int = 40
    RETRIEVER_K: int = 3        # 返回 top-k 个文档块
    RETRIEVER_FETCH_K: int = 8  # MMR 候选池扩大，保证小 chunk 下多样性

    # Agent 参数
    CONFIDENCE_THRESHOLD: float = 0.4  # 低于此阈值转人工
    MAX_ITERATIONS: int = 2   # PGE 最大重试次数（超过后强制接受）

    # 邮件
    IT_TEAM_EMAIL: str = os.getenv("IT_TEAM_EMAIL", "")
    SENDER_EMAIL: str = os.getenv("SENDER_EMAIL", "")

    # 服务
    SERVER_HOST: str = os.getenv("SERVER_HOST", "0.0.0.0")
    SERVER_PORT: int = int(os.getenv("SERVER_PORT", "8000"))


config = Config()
