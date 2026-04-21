"""
RAGAS 评估脚本 — 评估 RAG 检索和问答质量

指标对齐 RAGAS 标准框架:
  - Faithfulness:        回答是否忠于检索到的上下文（不编造）
  - Answer Relevancy:    回答是否切题
  - Context Precision:   检索到的 chunk 是否都与问题相关
  - Context Recall:      检索结果是否覆盖了标准答案所需的信息

测试集生成策略:
  - 使用 RAGAS TestsetGenerator 从知识库文档自动生成（推荐）
  - 覆盖三种题型: simple(直接问答) / reasoning(需推理) / multi_context(跨文档)
  - 生成结果缓存至 tests/ragas_testset.json，避免重复生成

依赖安装:
    pip install ragas datasets

运行方式:
    python tests/eval_ragas.py                        # 使用已缓存测试集评估
    python tests/eval_ragas.py --generate             # 重新生成测试集后评估
    python tests/eval_ragas.py --generate --n 50      # 生成 50 条（默认 40）
    python tests/eval_ragas.py --save                 # 保存评估报告到 logs/
"""

import sys
import os
# 确保从项目根目录导入 app 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import argparse
import json
from datetime import datetime
from pathlib import Path

TESTSET_CACHE = Path(__file__).parent / "ragas_testset.json"


# ==================================================
# 手写兜底测试集（TestsetGenerator 不可用时使用）
# 来自 knowledge_base/ 实际文档内容
# ==================================================

FALLBACK_CASES = [
    # VPN
    {"question": "如何在 Windows 上安装 VPN 客户端？",
     "ground_truth": "访问 IT 自服务门户 https://it.company.com/vpn，下载 GlobalProtect 客户端（Windows 版），双击安装包按提示完成安装，安装完成后重启电脑。"},
    {"question": "连接公司 VPN 需要哪些步骤？",
     "ground_truth": "打开 GlobalProtect 客户端，在服务器地址栏输入 vpn.company.com，输入公司邮箱账号和密码，完成手机上的 MFA 二次验证，连接成功后任务栏会显示绿色盾牌图标。"},
    {"question": "VPN 频繁断开怎么处理？",
     "ground_truth": "检查网络是否稳定，关闭占用大量带宽的应用，尝试切换到有线网络，或更新 VPN 客户端到最新版本。"},
    {"question": "VPN 连接后无法访问内网资源怎么办？",
     "ground_truth": "确认 VPN 状态为已连接，尝试断开后重新连接，清除 DNS 缓存：Windows 使用 ipconfig /flushdns，macOS 使用 sudo dscacheutil -flushcache。"},
    {"question": "macOS 如何安装 VPN 客户端？",
     "ground_truth": "打开 App Store 搜索 GlobalProtect 点击获取下载安装，或访问 IT 自服务门户下载 dmg 安装包。"},
    # WiFi
    {"question": "公司有哪些 WiFi 网络？",
     "ground_truth": "Company-Work（办公网络，可访问内网，需公司账号登录）、Company-Guest（访客网络，仅上网）、Company-IoT（物联网设备专用，请勿手动连接）。"},
    {"question": "办公室 WiFi 使用什么认证方式？",
     "ground_truth": "WPA2-Enterprise，用户名为公司邮箱地址，密码为公司统一认证密码。"},
    {"question": "办公 WiFi 密码是什么？",
     "ground_truth": "办公 WiFi（Company-Work）使用个人公司账号登录，不是统一密码；访客 WiFi 密码请联系前台获取，每周更换。"},
    {"question": "WiFi 连上后无法上网怎么解决？",
     "ground_truth": "确认连接的是 Company-Work 而非 Company-Guest，尝试忘记网络后重新连接，确认密码未过期（密码 90 天强制更换）。"},
    # 邮箱
    {"question": "企业邮箱附件大小限制是多少？",
     "ground_truth": "单封邮件附件限制为 50MB，超出限制请使用 OneDrive 共享链接发送大文件。"},
    {"question": "企业邮箱使用什么服务，网页版地址是什么？",
     "ground_truth": "企业邮箱使用 Microsoft 365，网页版地址为 https://outlook.office.com，邮箱总容量 50GB。"},
    {"question": "忘记企业邮箱密码怎么重置？",
     "ground_truth": "访问 https://passwordreset.company.com 自助重置，或联系 IT 帮助台提供工号进行人工重置，重置后临时密码有效期 24 小时。"},
    {"question": "如何在 iPhone 上配置企业邮箱？",
     "ground_truth": "下载 Microsoft Outlook App，输入公司邮箱地址，输入密码并完成 MFA 验证，授权完成后即可使用。"},
    {"question": "企业邮箱的初始密码有什么要求？",
     "ground_truth": "新密码至少 12 位，包含大写字母、小写字母、数字和特殊字符，不能与最近 5 次密码相同。"},
    {"question": "收不到外部邮件可能是什么原因？",
     "ground_truth": "检查垃圾邮件文件夹，确认发件人是否被加入了黑名单，如持续收不到请提交工单由 IT 检查邮件网关。"},
]


# ==================================================
# 从知识库自动生成测试集（RAGAS TestsetGenerator）
# ==================================================

async def generate_testset(n: int = 40) -> list[dict]:
    """
    使用 LLM 从知识库文档直接生成 QA 测试集。
    不依赖 ragas TestsetGenerator（避免版本兼容问题）。

    题型分布:
      - simple   (直接问答)     50%
      - scenario (场景/故障排查) 30%
      - cross_doc(跨文档综合)   20%
    """
    import json, re
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print("  加载知识库文档...")
    loader = DirectoryLoader(
        "knowledge_base",
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    raw_docs = loader.load()
    print(f"  已加载 {len(raw_docs)} 个文档")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=60,
        separators=["\n## ", "\n### ", "\n\n", "\n"],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"  切分为 {len(chunks)} 个 chunk，目标生成 {n} 条")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    # 每个 chunk 分配的题目数（向上取整，最后截断到 n）
    per_chunk = max(2, -(-n // len(chunks)))   # ceiling division

    PROMPT = """\
你是 IT 帮助台测试集生成专家。基于下面的知识库片段，生成 {k} 道高质量问答题。

知识库内容:
{content}

题型要求（按比例混合）:
- simple:   直接问答，答案可在原文中找到
- scenario: 场景/故障排查题，如"连不上 VPN 怎么办"
- cross:    综合题，需要结合上下文或多条信息才能回答

输出格式（只输出 JSON 数组，不要其他文字）:
[
  {{"question": "...", "ground_truth": "...", "evolution_type": "simple"}},
  ...
]"""

    cases: list[dict] = []
    for i, chunk in enumerate(chunks):
        print(f"  chunk [{i+1}/{len(chunks)}] 生成 {per_chunk} 条...", end=" ", flush=True)
        try:
            resp = await llm.ainvoke([
                SystemMessage(content="严格按 JSON 数组格式输出，不要 markdown 代码块。"),
                HumanMessage(content=PROMPT.format(k=per_chunk, content=chunk.page_content)),
            ])
            raw = resp.content.strip()
            # 去除可能的 ```json ``` 包裹
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            items = json.loads(raw)
            for item in items:
                if item.get("question") and item.get("ground_truth"):
                    cases.append({
                        "question":       item["question"].strip(),
                        "ground_truth":   item["ground_truth"].strip(),
                        "evolution_type": item.get("evolution_type", "simple"),
                    })
            print(f"✓ ({len(items)} 条)")
        except Exception as e:
            print(f"✗ 跳过 ({e})")

    # 去重（问题文本完全相同的）
    seen, unique = set(), []
    for c in cases:
        if c["question"] not in seen:
            seen.add(c["question"])
            unique.append(c)

    # 截断到目标数量
    result = unique[:n]
    print(f"\n  生成完成：共 {len(result)} 条（去重后）")
    return result


def load_testset() -> list[dict] | None:
    """从缓存文件加载测试集，不存在则返回 None"""
    if TESTSET_CACHE.exists():
        with open(TESTSET_CACHE, encoding="utf-8") as f:
            data = json.load(f)
        print(f"  已加载缓存测试集：{len(data['cases'])} 条（生成于 {data['generated_at']}）")
        return data["cases"]
    return None


def save_testset(cases: list[dict]):
    """将生成的测试集保存到缓存文件"""
    TESTSET_CACHE.parent.mkdir(exist_ok=True)
    with open(TESTSET_CACHE, "w", encoding="utf-8") as f:
        json.dump(
            {"generated_at": datetime.now().isoformat(), "cases": cases},
            f, ensure_ascii=False, indent=2,
        )
    print(f"  测试集已缓存至 {TESTSET_CACHE}")


# ==================================================
# 运行 Agent 收集回答和检索上下文
# ==================================================

async def collect_agent_outputs(cases: list[dict], verbose: bool = False) -> dict:
    """
    直接调用 RAG 管道（retrieve → LLM），绕过意图路由。
    verbose=True 时打印每条问题的实际回答，用于诊断 Answer Relevancy 偏低的原因。
    """
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    from app.rag import get_retriever
    from app.prompts import KNOWLEDGE_QA_PROMPT
    from app.config import config

    retriever = get_retriever()
    llm = ChatOpenAI(model=config.ANSWER_MODEL, temperature=0.1)

    questions, answers, contexts, ground_truths = [], [], [], []

    for i, case in enumerate(cases, 1):
        q = case["question"]
        etype = case.get("evolution_type", "")
        tag = f"[{etype}] " if etype else ""
        print(f"  [{i:2}/{len(cases)}] {tag}{q[:50]}...")

        # 检索上下文
        docs = retriever.invoke(q)
        ctx_list = [doc.page_content for doc in docs]
        context_text = "\n\n---\n\n".join(
            f"[文档 {j+1}] {doc.page_content}" for j, doc in enumerate(docs)
        )

        # 直接调用知识库问答 LLM（跳过意图分类）
        prompt = KNOWLEDGE_QA_PROMPT.format(context=context_text)
        resp = await llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=q),
        ])
        reply = resp.content

        if verbose:
            print(f"\n  {'─'*56}")
            print(f"  Q: {q}")
            print(f"  A: {reply}")
            print(f"  {'─'*56}\n")

        questions.append(q)
        answers.append(reply)
        contexts.append(ctx_list)
        ground_truths.append(case["ground_truth"])

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


# ==================================================
# 运行 RAGAS 评估
# ==================================================

async def run_ragas_eval(generate: bool = False, n: int = 40, save: bool = False, verbose: bool = False):
    try:
        from ragas import evaluate
        from datasets import Dataset
    except ImportError as e:
        print(f"\n❌ 缺少依赖: {e}")
        print("请先安装: pip install ragas datasets")
        return

    # ragas 0.2.x 用大写类名 + 实例化；0.1.x 用小写单例
    # AnswerRelevancy / ContextPrecision 需要 embedding model，用 ragas 的 wrapper 包装
    try:
        from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        _ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
        _ragas_emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

        metrics = [
            Faithfulness(llm=_ragas_llm),
            AnswerRelevancy(llm=_ragas_llm, embeddings=_ragas_emb),
            ContextPrecision(llm=_ragas_llm),
            ContextRecall(llm=_ragas_llm),
        ]
        _use_new_api = True
    except (ImportError, AttributeError):
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        _use_new_api = False

    # ---- 1. 获取测试集 ----
    cases = None

    if generate:
        print("\n🔨 使用 RAGAS TestsetGenerator 生成测试集...\n")
        try:
            cases = await generate_testset(n)
            save_testset(cases)
        except Exception as e:
            import traceback
            print(f"\n  ❌ TestsetGenerator 失败，完整错误:")
            traceback.print_exc()
            print(f"\n  ⚠️  退回到手写兜底测试集（15 条）")
            cases = FALLBACK_CASES
    else:
        print("\n📂 加载测试集...\n")
        cases = load_testset()
        if cases is None:
            print("  未找到缓存，使用手写兜底测试集（共 15 条）")
            print("  提示：运行 --generate 可自动从知识库生成更多样化的测试集\n")
            cases = FALLBACK_CASES

    # ---- 统计题型分布 ----
    type_counts: dict[str, int] = {}
    for c in cases:
        et = c.get("evolution_type", "manual")
        type_counts[et] = type_counts.get(et, 0) + 1

    # ---- 2. 运行 Agent 收集输出 ----
    print(f"🤖 运行 Agent（共 {len(cases)} 条问题）...\n")
    data = await collect_agent_outputs(cases, verbose=verbose)

    # ---- 3. RAGAS 评估 ----
    print("\n📊 运行 RAGAS 评估（使用 LLM 作为 Judge）...\n")
    dataset = Dataset.from_dict(data)
    result = evaluate(dataset=dataset, metrics=metrics)

    # ---- 4. 打印报告 ----
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 60)
    print("  RAGAS 评估报告")
    print(f"  时间: {ts}")
    print(f"  测试集规模: {len(cases)} 条")
    if type_counts:
        dist = "  |  ".join(f"{k}: {v}" for k, v in sorted(type_counts.items()))
        print(f"  题型分布: {dist}")
    print("=" * 60)

    metric_map = {
        "faithfulness":       ("Faithfulness     (忠实度)",       "回答是否忠于检索上下文，不编造信息"),
        "answer_relevancy":   ("Answer Relevancy (回答切题度)",    "回答是否与问题相关"),
        "context_precision":  ("Context Precision(检索精准率)",    "检索到的 chunk 是否都与问题相关"),
        "context_recall":     ("Context Recall   (检索召回率)",    "检索是否覆盖了答案所需的全部信息"),
    }

    # 兼容 ragas 0.1.x（dict-like）和 0.2.x（EvaluationResult，用 to_pandas() 取均值）
    def _get_score(res, key):
        try:
            return float(res[key])          # ragas 0.1.x
        except (TypeError, KeyError):
            pass
        try:
            import pandas as pd
            df = res.to_pandas()
            if key in df.columns:
                v = df[key].mean()
                return None if pd.isna(v) else float(v)
        except Exception:
            pass
        return None

    scores: dict[str, float] = {}
    for key, (label, desc) in metric_map.items():
        val = _get_score(result, key)
        if val is not None:
            scores[key] = val
            bar = "█" * int(val * 20)
            print(f"\n  {label}")
            print(f"    得分: {val:.4f}  [{bar:<20}]")
            print(f"    含义: {desc}")
        else:
            print(f"\n  {label}")
            print(f"    得分: N/A  (计算时出现异常，见上方警告)")

    if scores:
        avg = sum(scores.values()) / len(scores)
        print("\n" + "-" * 60)
        print(f"  综合均值: {avg:.4f}")
        print("=" * 60)

    # ---- 每题得分明细（重点看 answer_relevancy 最低的题）----
    try:
        import pandas as pd
        df = result.to_pandas()
        ar_col = "answer_relevancy" if "answer_relevancy" in df.columns else None
        if ar_col:
            print(f"\n{'─'*60}")
            print(f"  Answer Relevancy 逐题得分（升序，低分题需重点检查）")
            print(f"{'─'*60}")
            q_col = "user_input" if "user_input" in df.columns else "question"
            subset = df[[q_col, ar_col]].copy()
            subset.columns = ["question", "ar_score"]
            subset = subset.sort_values("ar_score")
            for _, row in subset.iterrows():
                score = row["ar_score"]
                flag = " ⚠️" if score < 0.5 else ""
                print(f"  {score:.3f}{flag}  {str(row['question'])[:60]}")
            print(f"{'─'*60}")
    except Exception:
        pass

    print(
        "\n业界对齐说明:\n"
        "  所有指标对齐 RAGAS 标准框架 (Es et al., 2023, arXiv:2309.15217)\n"
        "  Faithfulness / Answer Relevancy 使用 LLM-as-Judge\n"
        "  Context Precision / Recall 基于 ground_truth 计算"
    )

    if save:
        path = f"logs/ragas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs("logs", exist_ok=True)
        output = {
            "timestamp": ts,
            "n_cases": len(cases),
            "type_distribution": type_counts,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "overall": round(avg, 4) if scores else None,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\n📄 评估报告已保存至 {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true",
                        help="使用 RAGAS TestsetGenerator 从知识库重新生成测试集")
    parser.add_argument("--n", type=int, default=40,
                        help="生成测试集的条数（默认 40，--generate 时生效）")
    parser.add_argument("--save", action="store_true",
                        help="保存评估报告到 logs/")
    parser.add_argument("--verbose", action="store_true",
                        help="打印每条问题的实际回答，用于诊断 Answer Relevancy 偏低")
    args = parser.parse_args()
    asyncio.run(run_ragas_eval(generate=args.generate, n=args.n, save=args.save, verbose=args.verbose))
