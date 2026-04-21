"""
MCP 安全治理模块
提供三层防护：最小权限 / 高危拦截 / 调用审计
所有 MCP Server 共用此模块
"""

import json
import logging
import os
from datetime import datetime
from functools import wraps
from pathlib import Path


# ==================================================
# 1. RBAC 权限配置（最小权限原则）
# ==================================================

# 每个角色只开放必要的工具，默认拒绝
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "user": {
        "query_ticket",
        "query_my_tickets",
        "create_ticket",
    },
    "it_staff": {
        "query_ticket",
        "query_my_tickets",
        "create_ticket",
        "reset_password",      # IT 员工可以重置密码
        "notify_it_team",
    },
    "admin": {
        "query_ticket",
        "query_my_tickets",
        "create_ticket",
        "reset_password",
        "notify_it_team",
    },
}

# 模拟用户角色表（生产环境接企业 SSO/LDAP）
USER_ROLES: dict[str, str] = {
    "EMP001": "user",
    "EMP002": "user",
    "IT001":  "it_staff",
    "IT002":  "it_staff",
    "ADM001": "admin",
    "AGENT":  "admin",    # Agent 系统账号，代表系统自动调用
}

DEFAULT_ROLE = "user"   # 未知用户默认给最低权限


def get_user_role(user_id: str) -> str:
    return USER_ROLES.get(user_id, DEFAULT_ROLE)


def has_permission(user_id: str, tool_name: str) -> bool:
    role = get_user_role(user_id)
    allowed = ROLE_PERMISSIONS.get(role, set())
    return tool_name in allowed


# ==================================================
# 2. 高危操作拦截规则
# ==================================================

# 格式：{ "tool_name": [检查函数, ...] }
# 检查函数签名：(user_id: str, args: dict) -> str | None
# 返回 None 表示通过，返回字符串表示拦截原因

def _check_reset_password(user_id: str, args: dict) -> str | None:
    """密码重置：只能重置自己的账号，IT 以上角色才能重置他人"""
    target_user = args.get("user_id", "")
    role = get_user_role(user_id)
    if target_user != user_id and role not in ("it_staff", "admin"):
        return f"拒绝：普通用户只能重置自己的密码，不能重置 {target_user}"
    return None


def _check_notify_it_team(user_id: str, args: dict) -> str | None:
    """邮件通知：防止消息内容注入恶意内容"""
    message = args.get("user_message", "")
    banned_keywords = ["<script", "DROP TABLE", "rm -rf", "eval("]
    for kw in banned_keywords:
        if kw.lower() in message.lower():
            return f"拒绝：消息内容包含禁止关键词 '{kw}'"
    if len(message) > 2000:
        return "拒绝：消息内容超过 2000 字符限制"
    return None


def _check_create_ticket(user_id: str, args: dict) -> str | None:
    """工单创建：禁止优先级滥用"""
    priority = args.get("priority", "中")
    role = get_user_role(user_id)
    if priority == "紧急" and role not in ("it_staff", "admin"):
        return "拒绝：普通用户不能创建紧急优先级工单，请联系 IT 人员"
    return None


HIGH_RISK_RULES: dict[str, list] = {
    "reset_password": [_check_reset_password],
    "notify_it_team": [_check_notify_it_team],
    "create_ticket":  [_check_create_ticket],
}


def check_high_risk(user_id: str, tool_name: str, args: dict) -> str | None:
    """运行所有高危检查，返回第一个命中的拦截原因，None 表示全部通过"""
    rules = HIGH_RISK_RULES.get(tool_name, [])
    for rule in rules:
        reason = rule(user_id, args)
        if reason:
            return reason
    return None


# ==================================================
# 3. 审计日志
# ==================================================

LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# 结构化 JSON 日志（方便后续接 SIEM / ELK）
_audit_handler = logging.FileHandler(LOG_DIR / "audit.log", encoding="utf-8")
_audit_handler.setFormatter(logging.Formatter("%(message)s"))
audit_logger = logging.getLogger("mcp.audit")
audit_logger.setLevel(logging.INFO)
audit_logger.addHandler(_audit_handler)
audit_logger.propagate = False


def write_audit_log(
    tool_name: str,
    user_id: str,
    args: dict,
    result: str,
    blocked: bool = False,
    block_reason: str = "",
):
    record = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "tool": tool_name,
        "user_id": user_id,
        "role": get_user_role(user_id),
        "args": _sanitize_args(args),      # 脱敏处理
        "blocked": blocked,
        "block_reason": block_reason,
        "result_snippet": result[:200],    # 只记录前 200 字符
    }
    audit_logger.info(json.dumps(record, ensure_ascii=False))


def _sanitize_args(args: dict) -> dict:
    """脱敏：遮盖敏感字段"""
    sensitive_keys = {"password", "token", "secret", "credential"}
    return {
        k: "***REDACTED***" if k.lower() in sensitive_keys else v
        for k, v in args.items()
    }


# ==================================================
# 4. 统一安全装饰器
# ==================================================

def secure_tool(tool_name: str):
    """
    MCP 工具安全装饰器，串联三层防护：
      权限检查 → 高危拦截 → 执行 → 审计日志

    用法：
        @mcp.tool()
        @secure_tool("reset_password")
        def reset_password(user_id: str, system_name: str, caller_id: str = "unknown") -> str:
            ...

    约定：工具函数的第一个含 "caller" 或名为 "caller_id" 的参数为调用者工号
    如果工具本身的 user_id 参数就是调用者，也可以直接传
    """
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            # 提取调用者 ID（约定用 caller_id 参数传入）
            caller_id = kwargs.get("caller_id", kwargs.get("user_id", "unknown"))

            # 层 1：权限检查
            if not has_permission(caller_id, tool_name):
                role = get_user_role(caller_id)
                reason = f"权限不足：角色 '{role}' 无权调用 '{tool_name}'"
                write_audit_log(tool_name, caller_id, kwargs, "", blocked=True, block_reason=reason)
                return f"🚫 {reason}"

            # 层 2：高危拦截
            block_reason = check_high_risk(caller_id, tool_name, kwargs)
            if block_reason:
                write_audit_log(tool_name, caller_id, kwargs, "", blocked=True, block_reason=block_reason)
                return f"🚫 {block_reason}"

            # 层 3：执行工具
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                result = f"工具执行异常: {str(e)}"

            # 层 4：写审计日志
            write_audit_log(tool_name, caller_id, kwargs, str(result))
            return result

        return wrapper
    return decorator
