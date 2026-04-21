"""
Gmail MCP Server
独立进程，负责所有 Gmail 相关操作
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from security import secure_tool

load_dotenv()

mcp = FastMCP("gmail")

IT_TEAM_EMAIL = os.getenv("IT_TEAM_EMAIL", "")


def _get_gmail_service():
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    SCOPES = ["https://www.googleapis.com/auth/gmail.send"]
    TOKEN_FILE = "token.json"
    CREDENTIALS_FILE = "credentials.json"

    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


@mcp.tool()
@secure_tool("notify_it_team")
def notify_it_team(user_message: str, user_id: str, caller_id: str = "unknown") -> str:
    """通知 IT 团队有用户需要人工支持。
    参数:
      user_message: 用户描述的问题内容
      user_id: 被通知的用户工号
      caller_id: 发起调用的用户工号（用于权限校验）
    """
    import base64
    from email.mime.text import MIMEText

    if not IT_TEAM_EMAIL:
        return "⚠️ 未配置 IT_TEAM_EMAIL，邮件未发送。"

    subject = f"[IT Helpdesk] 用户 {user_id} 需要人工支持"
    body = (
        f"用户工号: {user_id}\n"
        f"问题描述:\n{user_message}\n\n"
        f"请尽快联系该用户，谢谢。\n"
        f"— IT Helpdesk Agent"
    )

    try:
        service = _get_gmail_service()
        message = MIMEText(body, "plain", "utf-8")
        message["to"] = IT_TEAM_EMAIL
        message["subject"] = subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        service.users().messages().send(userId="me", body={"raw": raw}).execute()
        return f"✅ 已发送邮件通知至 {IT_TEAM_EMAIL}"
    except Exception as e:
        return f"❌ 邮件发送失败: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
