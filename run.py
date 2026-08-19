#!/usr/bin/env python3
"""
RAG Demo 命令行入口。

用法：
    python run.py "如何重置密码"        # 应命中，返回答案+来源
    python run.py "今天天气怎么样"      # 越界，触发拒答转人工
    python run.py                        # 不带参数，跑内置演示（命中+拒答各一例）

展示内容对应核心机制：TOP3 候选（Rerank）、两路得分（α混合检索）、
命中作答+来源绑定（可溯源）、低分拒答（越界即拒答）。
"""

import sys

from rag.pipeline import RagPipeline
import config


def show(query, result):
    print("=" * 60)
    print(f"问题：{query}")
    print("-" * 60)

    # 检索过程透明展示：TOP_K 候选及两路得分
    print(f"检索候选（Rerank 取 TOP{config.RERANK_TOP_K}，α={config.ALPHA}）：")
    if not result["candidates"]:
        print("  （无候选）")
    for i, c in enumerate(result["candidates"], 1):
        print(f"  {i}. [{c['id']}] {c['question']}")
        print(f"     融合分={c['score']}  (稠密={c['dense']} / 稀疏={c['sparse']})  绝对相关={c['dense_raw']}")
    print(f"拒答阈值：{config.REJECT_THRESHOLD}    TOP1 绝对相关：{result.get('top_relevance', 0.0)}")
    print("-" * 60)

    if result["rejected"]:
        print("结果：⛔ 拒答转人工")
        print(f"说明：{result.get('message', '')}")
    else:
        mode_label = "真·Claude 生成" if result.get("mode") == "llm" else "降级·抽取式(大模型不可用)"
        print(f"结果：✅ 命中作答　[{mode_label}]")
        print(f"答案：{result['answer']}")
        print("来源（可溯源）：")
        for s in result["sources"]:
            print(f"  - [{s['id']}] {s['source']}")
    print("=" * 60 + "\n")


def main():
    pipe = RagPipeline()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show(query, pipe.answer(query))
        return

    # 无参数：内置演示
    print("\n【内置演示】不带参数运行，示范一个命中问题 + 一个越界问题\n")
    for q in ["如何重置登录密码", "帮我预测明天的股票走势"]:
        show(q, pipe.answer(q))


if __name__ == "__main__":
    main()
