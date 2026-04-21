"""
知识库导入脚本
将 knowledge_base/ 目录下的文档导入向量数据库

用法:
    python scripts/ingest_docs.py
"""

import sys
import os

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.rag import build_knowledge_base


def main():
    print("📚 开始导入知识库文档...\n")
    result = build_knowledge_base()
    if result:
        print("\n🎉 知识库导入完成！可以启动 Agent 了。")
    else:
        print("\n⚠️  未找到文档，请在 knowledge_base/ 目录下添加 .md 文件。")


if __name__ == "__main__":
    main()
