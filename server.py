"""
API 服务
提供 HTTP 接口供前端或企业 IM 调用
"""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from app.graph import build_graph
from app.config import config


# --------------------------------------------------
# Agent 实例（应用启动时初始化一次）
# --------------------------------------------------
agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global agent
    print("🚀 正在初始化 IT Helpdesk Agent...")
    agent = build_graph(with_memory=True)
    print("✅ Agent 初始化完成")
    yield
    print("👋 Agent 关闭")


# --------------------------------------------------
# FastAPI 应用
# --------------------------------------------------
app = FastAPI(
    title="IT Helpdesk Agent API",
    description="基于 LangGraph 的企业内部 IT 问答机器人",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS（开发环境允许所有来源，生产环境应限制）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境改为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 请求/响应模型
# --------------------------------------------------

class ChatRequest(BaseModel):
    """聊天请求"""
    message: str = Field(..., description="用户消息", examples=["VPN 怎么连接？"])
    user_id: str = Field(default="anonymous", description="用户工号")
    user_name: str = Field(default="", description="用户姓名")
    user_department: str = Field(default="", description="用户部门")
    thread_id: str | None = Field(
        default=None,
        description="会话 ID，同一会话保持一致以支持多轮对话。不传则自动生成。",
    )


class ChatResponse(BaseModel):
    """聊天响应"""
    reply: str = Field(..., description="Agent 回复")
    intent: str = Field(default="", description="识别到的意图")
    needs_human: bool = Field(default=False, description="是否需要转人工")
    thread_id: str = Field(..., description="会话 ID（后续请求请携带）")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "ok"
    service: str = "it-helpdesk-agent"


# --------------------------------------------------
# API 端点
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    return HealthResponse()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    与 IT Helpdesk Agent 对话

    - 首次对话不需要传 thread_id，系统会自动生成
    - 后续同一会话请携带返回的 thread_id 以保持上下文
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent 尚未初始化")

    # 生成或使用已有的 thread_id
    thread_id = req.thread_id or str(uuid.uuid4())

    try:
        # 调用 Agent
        config_dict = {"configurable": {"thread_id": thread_id}}

        result = agent.invoke(
            {
                "messages": [HumanMessage(content=req.message)],
                "user_id": req.user_id,
                "user_name": req.user_name,
                "user_department": req.user_department,
                "needs_human": False,
                "confidence": 1.0,
                "intent": "",
                "retrieved_context": "",
                "ticket_info": {},
                "user_profile_context": "",
            },
            config=config_dict,
        )

        # 提取最后一条 AI 回复
        reply = ""
        for msg in reversed(result["messages"]):
            if isinstance(msg, type(result["messages"][0])):
                if hasattr(msg, "content") and msg.content:
                    reply = msg.content
                    break

        if not reply:
            reply = "抱歉，我暂时无法处理你的请求，请稍后再试。"

        return ChatResponse(
            reply=reply,
            intent=result.get("intent", ""),
            needs_human=result.get("needs_human", False),
            thread_id=thread_id,
        )

    except Exception as e:
        print(f"❌ 处理请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")


# --------------------------------------------------
# 启动入口
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=True,  # 开发环境开启热重载
    )
