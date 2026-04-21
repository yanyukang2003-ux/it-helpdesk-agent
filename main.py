"""
命令行交互模式
通过 MCP 客户端连接 Gmail 和 Ticket 两个独立服务器，获取工具后注入 Agent

用法:
    python main.py
"""

import asyncio
import sys
import os
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.graph import build_graph


# MCP 服务器配置
# transport=stdio：agent 启动时自动拉起子进程，通过标准输入输出通信
MCP_SERVERS = {
    "gmail": {
        "command": sys.executable,
        "args": [os.path.join(os.path.dirname(__file__), "mcp-servers", "gmail_server.py")],
        "transport": "stdio",
    },
    "tickets": {
        "command": sys.executable,
        "args": [os.path.join(os.path.dirname(__file__), "mcp-servers", "ticket_server.py")],
        "transport": "stdio",
    },
}


async def main():
    print("=" * 50)
    print("🤖 IT Helpdesk Agent - 命令行测试模式")
    print("=" * 50)

    print("🔌 正在连接 MCP 服务器...")
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()
    print(f"✅ 已加载 {len(tools)} 个工具: {[t.name for t in tools]}\n")

    agent = build_graph(tools=tools, with_memory=True)
    thread_id = "cli-test-001"
    run_config = {"configurable": {"thread_id": thread_id}}

    print("输入你的问题，输入 'quit' 或 'exit' 退出\n")

    while True:
        try:
            user_input = input("👤 你: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("👋 再见！")
            break

        try:
            result = await agent.ainvoke(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "user_id": "EMP001",
                    "user_name": "测试用户",
                    "user_department": "工程部",
                    "needs_human": False,
                    "confidence": 1.0,
                    "intent": "",
                    "retrieved_context": "",
                    "ticket_info": {},
                    "user_profile_context": "",
                },
                config=run_config,
            )

            reply = result["messages"][-1].content
            intent = result.get("intent", "")
            print(f"\n🤖 Agent [{intent}]: {reply}\n")

            # ── PGE 诊断信息 ──────────────────────────────────────
            if intent == "knowledge_qa":
                import json as _json
                score      = result.get("eval_score")
                iteration  = result.get("iteration", 0)
                feedback   = result.get("eval_feedback", "")
                dimensions = result.get("eval_dimensions", {})
                plan_raw   = result.get("plan", "")
                confidence = result.get("confidence", 0.0)

                print("\n" + "═" * 56)
                print("  PGE 完整诊断")
                print("═" * 56)

                # ── 1. Planner 输出 ──
                print("\n【1. Planner 输出】")
                if plan_raw:
                    try:
                        plan = _json.loads(plan_raw)
                        print(f"  approach        : {plan.get('approach', '')}")
                        tools = plan.get('tools_needed', [])
                        print(f"  tools_needed    : {tools if tools else '无'}")
                        for req in plan.get('key_requirements', []):
                            print(f"  key_requirement : {req}")
                        for crit in plan.get('quality_criteria', []):
                            print(f"  quality_criteria: {crit}")
                    except Exception:
                        print(f"  {plan_raw}")

                # ── 2. Generator 输出 ──
                print(f"\n【2. Generator 输出】")
                print(f"  执行次数  : {iteration} 次{'（首次通过）' if iteration == 1 else '（发生了重试）'}")
                if confidence:
                    bar_c = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
                    print(f"  RAG 置信度: {confidence:.3f}  [{bar_c}]")

                # ── 3. Evaluator 输出 ──
                print(f"\n【3. Evaluator 输出】")
                if score is not None:
                    bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
                    verdict = "✅ 接受" if score >= 0.7 else "⚠️ 强制接受（已达最大迭代）"
                    print(f"  综合分数  : {score:.3f}  [{bar}]  {verdict}")
                if dimensions:
                    def dim_bar(v):
                        if v is None: return "N/A"
                        return f"{v:.2f} [{'█' * int(v*10)}{'░' * (10-int(v*10))}]"
                    print(f"  相关性×0.4: {dim_bar(dimensions.get('relevance'))}")
                    print(f"  忠实性×0.3: {dim_bar(dimensions.get('faithfulness'))}")
                    print(f"  完整性×0.2: {dim_bar(dimensions.get('completeness'))}")
                    print(f"  简洁性×0.1: {dim_bar(dimensions.get('conciseness'))}")
                if feedback:
                    print(f"  改进反馈  : {feedback}")
                else:
                    print(f"  改进反馈  : 无（答案已通过）")

                print("═" * 56)
            # ─────────────────────────────────────────────────────

        except Exception as e:
            print(f"\n❌ 出错了: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
