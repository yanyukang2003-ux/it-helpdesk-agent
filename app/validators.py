"""
工具参数 Schema 校验模块
在 LLM 生成的工具调用参数真正执行前进行结构和值域校验
"""

import re
from pydantic import BaseModel, field_validator


# ==================================================
# 各工具的参数 Schema
# ==================================================

class QueryTicketArgs(BaseModel):
    ticket_id: str

    @field_validator("ticket_id")
    def validate_ticket_id(cls, v):
        v = v.strip().upper()
        if not re.match(r"^TK-\d+$", v):
            raise ValueError(f"工单号格式错误: {v}，应为 TK-XXXX")
        return v


class QueryMyTicketsArgs(BaseModel):
    user_id: str

    @field_validator("user_id")
    def validate_user_id(cls, v):
        if not re.match(r"^[A-Za-z]{2,5}\d{3,6}$", v):
            raise ValueError(f"用户工号格式错误: {v}")
        return v


class CreateTicketArgs(BaseModel):
    title: str
    description: str
    category: str
    priority: str = "中"

    @field_validator("title", "description")
    def no_injection(cls, v):
        from app.sanitize import check_injection
        hit = check_injection(v)
        if hit:
            raise ValueError(f"内容包含禁止关键词: {hit}")
        if len(v) > 500:
            raise ValueError("内容超过 500 字符限制")
        return v

    @field_validator("category")
    def validate_category(cls, v):
        allowed = {"硬件", "软件", "网络", "账号", "其他"}
        if v not in allowed:
            raise ValueError(f"不支持的分类: {v}，允许值: {allowed}")
        return v

    @field_validator("priority")
    def validate_priority(cls, v):
        allowed = {"低", "中", "高", "紧急"}
        if v not in allowed:
            raise ValueError(f"不支持的优先级: {v}，允许值: {allowed}")
        return v


class ResetPasswordArgs(BaseModel):
    user_id: str
    system_name: str

    @field_validator("user_id")
    def validate_user_id(cls, v):
        if not re.match(r"^[A-Za-z]{2,5}\d{3,6}$", v):
            raise ValueError(f"用户工号格式错误: {v}")
        return v

    @field_validator("system_name")
    def validate_system(cls, v):
        allowed = {"邮箱", "VPN", "OA", "ERP", "钉钉", "企业微信", "飞书"}
        if v not in allowed:
            raise ValueError(f"不支持的系统: {v}，允许值: {allowed}")
        return v


class NotifyItTeamArgs(BaseModel):
    user_message: str
    user_id: str
    caller_id: str = "unknown"

    @field_validator("user_message")
    def validate_message(cls, v):
        from app.sanitize import check_injection
        hit = check_injection(v)
        if hit:
            raise ValueError(f"消息内容包含禁止关键词: {hit}")
        if len(v) > 2000:
            raise ValueError("消息超过 2000 字符限制")
        return v


# 工具名 → Schema 映射
SCHEMA_MAP: dict[str, type[BaseModel]] = {
    "query_ticket": QueryTicketArgs,
    "query_my_tickets": QueryMyTicketsArgs,
    "create_ticket": CreateTicketArgs,
    "reset_password": ResetPasswordArgs,
    "notify_it_team": NotifyItTeamArgs,
}


def validate_tool_args(tool_name: str, args: dict) -> str | None:
    """
    校验工具参数。
    返回 None 表示通过，返回字符串表示校验失败原因。
    """
    schema_cls = SCHEMA_MAP.get(tool_name)
    if not schema_cls:
        return None  # 未注册 schema 的工具放行
    try:
        schema_cls(**args)
        return None
    except Exception as e:
        return str(e)
