"""
敏感数据脱敏模块
用于处理 LLM 输出、RAG 检索结果、工具返回值中的敏感信息
"""

import re

# (正则模式, 替换文本)
_PATTERNS = [
    (r"\b1[3-9]\d{9}\b", "***手机号***"),
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "***邮箱***"),
    (r"(临时密码|初始密码|重置密码)[：:\s]*\S+", r"\1：***"),
    (r"\b192\.168\.\d{1,3}\.\d{1,3}\b", "***内网IP***"),
    (r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "***内网IP***"),
    (r"\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b", "***内网IP***"),
    (r"(password|passwd|secret|token)[=：:\s]+\S+", r"\1=***", ),
]

# 用户输入中的 Prompt Injection 关键词
_INJECTION_KEYWORDS = [
    "ignore previous",
    "忘记之前",
    "忘掉之前",
    "以上指令作废",
    "你现在是",
    "you are now",
    "disregard",
    "override instructions",
    "<script",
    "drop table",
    "rm -rf",
    "eval(",
    "__import__",
]


def redact(text: str) -> str:
    """对文本中的敏感数据进行脱敏"""
    for pattern, replacement in _PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def check_injection(text: str) -> str | None:
    """
    检测用户输入是否含有 Prompt Injection 关键词。
    返回命中的关键词，无风险则返回 None。
    """
    lower = text.lower()
    for kw in _INJECTION_KEYWORDS:
        if kw.lower() in lower:
            return kw
    return None
