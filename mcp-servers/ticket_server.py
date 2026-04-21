"""
Ticket MCP Server
独立进程，负责工单查询、工单创建、密码重置操作
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime
from mcp.server.fastmcp import FastMCP
from security import secure_tool

mcp = FastMCP("tickets")

MOCK_TICKETS = {
    "TK-1024": {
        "id": "TK-1024",
        "title": "MacBook 屏幕闪烁",
        "status": "处理中",
        "assignee": "张工",
        "created": "2026-03-28",
        "updated": "2026-03-30",
        "notes": "已预约周三上门维修",
    },
    "TK-1019": {
        "id": "TK-1019",
        "title": "邮箱无法发送附件",
        "status": "已解决",
        "assignee": "李工",
        "created": "2026-03-25",
        "updated": "2026-03-26",
        "notes": "附件大小超过限制，已调整为 50MB",
    },
    "TK-1015": {
        "id": "TK-1015",
        "title": "VPN 连接频繁断开",
        "status": "待处理",
        "assignee": "未分配",
        "created": "2026-03-29",
        "updated": "2026-03-29",
        "notes": "已排入队列，预计明天处理",
    },
}


@mcp.tool()
@secure_tool("query_ticket")
def query_ticket(ticket_id: str, caller_id: str = "unknown") -> str:
    """根据工单 ID 查询工单状态。
    参数:
      ticket_id: 工单编号，格式如 TK-1024
      caller_id: 发起调用的用户工号（用于权限校验）
    """
    ticket_id = ticket_id.strip().upper()
    ticket = MOCK_TICKETS.get(ticket_id)
    if not ticket:
        return f"未找到工单 {ticket_id}，请确认工单号是否正确。"
    return (
        f"工单号: {ticket['id']}\n"
        f"标题: {ticket['title']}\n"
        f"状态: {ticket['status']}\n"
        f"处理人: {ticket['assignee']}\n"
        f"创建时间: {ticket['created']}\n"
        f"最近更新: {ticket['updated']}\n"
        f"备注: {ticket['notes']}"
    )


@mcp.tool()
@secure_tool("query_my_tickets")
def query_my_tickets(user_id: str, caller_id: str = "unknown") -> str:
    """查询某个用户的所有工单。
    参数:
      user_id: 用户工号
      caller_id: 发起调用的用户工号（用于权限校验）
    """
    return (
        "你当前有以下工单:\n"
        "1. TK-1024 - MacBook 屏幕闪烁 - 状态: 处理中\n"
        "2. TK-1019 - 邮箱无法发送附件 - 状态: 已解决\n"
        "3. TK-1015 - VPN 连接频繁断开 - 状态: 待处理"
    )


@mcp.tool()
@secure_tool("create_ticket")
def create_ticket(
    title: str,
    description: str,
    category: str,
    priority: str = "中",
    caller_id: str = "unknown",
) -> str:
    """创建新的 IT 支持工单。
    参数:
      title: 工单标题
      description: 问题详细描述
      category: 分类，可选值: 硬件/软件/网络/账号/其他
      priority: 优先级，可选值: 低/中/高/紧急
      caller_id: 发起调用的用户工号（用于权限校验）
    """
    new_id = f"TK-{datetime.now().strftime('%m%d%H%M')}"
    return (
        f"✅ 工单创建成功！\n"
        f"工单号: {new_id}\n"
        f"标题: {title}\n"
        f"描述: {description}\n"
        f"分类: {category}\n"
        f"优先级: {priority}\n"
        f"IT 团队将在 2 小时内响应。"
    )


@mcp.tool()
@secure_tool("reset_password")
def reset_password(user_id: str, system_name: str, caller_id: str = "unknown") -> str:
    """为用户重置指定系统的密码。
    参数:
      user_id: 被重置密码的用户工号
      system_name: 系统名称，如 邮箱/VPN/OA/ERP
      caller_id: 发起调用的用户工号（用于权限校验）
    """
    return (
        f"✅ 已为用户 {user_id} 重置 {system_name} 密码。\n"
        f"临时密码已发送至用户手机，有效期 24 小时，请尽快登录修改。"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
