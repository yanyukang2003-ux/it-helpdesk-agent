"""
分层记忆模块
- 长期记忆：按 user_id 持久化用户偏好和历史摘要（JSON 文件）
- 短期压缩：单次会话消息超过阈值时压缩旧消息（within-session）
- 滚动压缩：每次会话结束都保存摘要；摘要列表满时将最旧的若干条二次压缩为元摘要
"""

import json
from pathlib import Path
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

from app.config import config

# 长期记忆存储目录
MEMORY_DIR = Path(__file__).parent.parent / "user_memory"
MEMORY_DIR.mkdir(exist_ok=True)

# 短期记忆保留最近 N 条消息，超出则压缩（within-session）
SHORT_TERM_LIMIT = 10

# 滚动压缩参数
MAX_SUMMARIES = 5      # 最多保留 N 条摘要
COMPRESS_COUNT = 3     # 列表满时，将最旧的 N 条压缩为 1 条元摘要

_summary_llm = ChatOpenAI(model=config.ROUTER_MODEL, temperature=0)


# ==================================================
# 长期记忆：用户画像
# ==================================================

def _profile_path(user_id: str) -> Path:
    return MEMORY_DIR / f"{user_id}.json"


def load_user_profile(user_id: str) -> dict:
    """加载用户长期记忆，不存在则返回空画像"""
    path = _profile_path(user_id)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "user_id": user_id,
        "preferred_language": "zh",
        "common_systems": [],        # 常用系统：邮箱/VPN/OA 等
        "issue_history": [],         # 历史问题类型统计
        "conversation_summaries": [], # 历史会话摘要列表
        "last_seen": "",
    }


def save_user_profile(profile: dict) -> None:
    """持久化用户画像"""
    profile["last_seen"] = datetime.utcnow().isoformat() + "Z"
    path = _profile_path(profile["user_id"])
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def update_issue_history(profile: dict, intent: str) -> dict:
    """记录本次问题类型到历史统计"""
    history = profile.get("issue_history", [])
    for entry in history:
        if entry["intent"] == intent:
            entry["count"] += 1
            return profile
    history.append({"intent": intent, "count": 1})
    profile["issue_history"] = history
    return profile


def format_profile_for_prompt(profile: dict) -> str:
    """将用户画像格式化为 prompt 可用的文本"""
    if not profile or profile["user_id"] == "anonymous":
        return ""

    lines = []

    if profile.get("common_systems"):
        lines.append(f"该用户常用系统: {', '.join(profile['common_systems'])}")

    if profile.get("issue_history"):
        top = sorted(profile["issue_history"], key=lambda x: x["count"], reverse=True)[:3]
        desc = "、".join(f"{e['intent']}({e['count']}次)" for e in top)
        lines.append(f"历史高频问题类型: {desc}")

    summaries = profile.get("conversation_summaries", [])
    if summaries:
        if len(summaries) == 1:
            lines.append(f"上次对话摘要: {summaries[0]['summary']}")
        else:
            parts = "\n".join(
                f"- [{s.get('timestamp', '')[:10]}] {s['summary']}"
                for s in reversed(summaries)
            )
            lines.append(f"历史对话摘要（由近及远）:\n{parts}")

    return "\n".join(lines) if lines else ""


# ==================================================
# 摘要压缩：短期记忆管理
# ==================================================

async def maybe_compress_messages(
    messages: list[BaseMessage],
    user_id: str,
) -> list[BaseMessage]:
    """
    当单次会话消息超过 SHORT_TERM_LIMIT 时，将旧消息压缩为摘要（within-session）。
    只压缩 context window，不写入长期记忆（由 save_session_summary 负责）。
    返回压缩后的消息列表（摘要 SystemMessage + 最近几轮消息）。
    """
    if len(messages) <= SHORT_TERM_LIMIT:
        return messages

    keep_recent = 4
    to_compress = messages[:-keep_recent]
    recent = messages[-keep_recent:]

    summary = await _summarize_messages(to_compress)

    summary_msg = SystemMessage(content=f"[对话历史摘要]\n{summary}")
    return [summary_msg] + list(recent)


# ==================================================
# 滚动压缩：跨会话长期记忆管理
# ==================================================

async def save_session_summary(
    messages: list[BaseMessage],
    user_id: str,
    intent: str,
) -> None:
    """
    会话结束时调用：生成本次对话摘要并持久化。
    摘要列表满（>= MAX_SUMMARIES）时，先将最旧的 COMPRESS_COUNT 条压缩为 1 条元摘要，
    再追加新摘要，实现无限滚动。
    """
    if user_id == "anonymous" or not messages:
        return

    real_messages = [
        m for m in messages
        if isinstance(m, (HumanMessage, AIMessage))
        or (hasattr(m, "type") and m.type in ("human", "ai"))
    ]
    if not real_messages:
        return

    summary = await _summarize_messages(real_messages)

    profile = load_user_profile(user_id)
    summaries = profile.get("conversation_summaries", [])

    if len(summaries) >= MAX_SUMMARIES:
        old   = summaries[:COMPRESS_COUNT]
        kept  = summaries[COMPRESS_COUNT:]
        meta  = await _compress_old_summaries(old)
        summaries = [meta] + kept
        print(f"🗜️  滚动压缩：{COMPRESS_COUNT} 条旧摘要 → 1 条元摘要")

    summaries.append({
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "intent": intent,
        "summary": summary,
    })

    profile["conversation_summaries"] = summaries
    save_user_profile(profile)
    print(f"💾 已保存会话摘要（共 {len(summaries)} 条）: {user_id}")


async def _compress_old_summaries(summaries: list[dict]) -> dict:
    """将多条历史摘要压缩为一条元摘要"""
    combined = "\n".join(
        f"[{s.get('timestamp', '')[:10]} / {s.get('intent', '')}] {s['summary']}"
        for s in summaries
    )
    try:
        resp = await _summary_llm.ainvoke([
            SystemMessage(content=(
                "请将以下多条历史对话摘要合并压缩为一段简洁的综合摘要（150字以内），"
                "保留用户遇到过的问题类型、已解决/未解决的事项、以及重要的用户特征。"
                "直接输出摘要文字，不要添加任何额外内容。"
            )),
            HumanMessage(content=combined),
        ])
        meta_summary = resp.content
    except Exception:
        meta_summary = " | ".join(s["summary"] for s in summaries)

    return {
        "timestamp": summaries[-1].get("timestamp", datetime.utcnow().isoformat() + "Z"),
        "intent": "meta",
        "summary": f"[综合摘要] {meta_summary}",
    }


async def _summarize_messages(messages: list[BaseMessage]) -> str:
    """调用 LLM 将消息列表压缩为摘要"""
    conversation_text = "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else 'Agent'}: {m.content}"
        for m in messages
        if hasattr(m, "content") and m.content
    )
    try:
        response = await _summary_llm.ainvoke([
            SystemMessage(content=(
                "请将以下对话历史压缩为一段简洁的摘要（100字以内），"
                "重点保留：用户遇到的问题、已采取的行动、未解决的事项。"
                "不要添加任何额外内容，直接输出摘要文字。"
            )),
            HumanMessage(content=conversation_text),
        ])
        return response.content
    except Exception as e:
        # 压缩失败时返回简单截断
        return f"[摘要生成失败，已压缩 {len(messages)} 条历史消息]"
