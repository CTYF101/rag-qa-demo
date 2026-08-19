#!/usr/bin/env python3
"""
RAG 评估脚本：用一批标注问题量化系统表现。

对应产品设计策略「建立人工反馈打分与 Badcase 收集机制，定期复盘检索未命中、答非所问」。

评估两类问题（均只跑检索+拒答判断，不调大模型 —— 保证确定性、不受限流影响）：
- should_hit：应命中的问题，标了期望的父文档 id。看是否命中、且命中对文档。
- should_reject：越界问题。看是否被正确拒答。

产出三个指标 + 一份 badcase 清单（复盘用）：
- 命中率（should_hit 中被正确命中到期望文档的比例）
- 拒答准确率（should_reject 中被正确拒答的比例）
- badcase：漏答（该命中却拒答）、答错文档（命中了但不是期望文档）、
           漏拒（该拒答却命中）—— 正是下一轮该复盘迭代的样本。
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.pipeline import RagPipeline

TESTSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testset.json")


def main():
    with open(TESTSET, "r", encoding="utf-8") as f:
        testset = json.load(f)

    pipe = RagPipeline()
    badcases = []

    # ── should_hit ──
    hit_total = len(testset["should_hit"])
    hit_ok = 0
    for case in testset["should_hit"]:
        q, expect = case["query"], case["expect_doc"]
        r = pipe.answer(q, skip_generation=True)
        if r["rejected"]:
            badcases.append(("漏答", q, f"期望命中 {expect}，却被拒答"))
        elif r.get("top_doc_id") != expect:
            badcases.append(("答错文档", q, f"期望 {expect}，实际命中 {r.get('top_doc_id')}"))
        else:
            hit_ok += 1

    # ── should_reject ──
    rej_total = len(testset["should_reject"])
    rej_ok = 0
    for case in testset["should_reject"]:
        q = case["query"]
        r = pipe.answer(q, skip_generation=True)
        if r["rejected"]:
            rej_ok += 1
        else:
            badcases.append(("漏拒", q, f"应拒答，却命中 {r.get('top_doc_id')}（相关性 {r.get('top_relevance')}）"))

    # ── 报告 ──
    print("=" * 60)
    print("RAG 评估报告")
    print("=" * 60)
    print(f"命中率（should_hit）  ： {hit_ok}/{hit_total} = {hit_ok/hit_total:.0%}")
    print(f"拒答准确率（reject）  ： {rej_ok}/{rej_total} = {rej_ok/rej_total:.0%}")
    print(f"badcase 总数         ： {len(badcases)}")
    print("-" * 60)
    if badcases:
        print("Badcase 清单（下一轮复盘迭代的样本）：")
        for kind, q, detail in badcases:
            print(f"  [{kind}] {q}")
            print(f"         → {detail}")
    else:
        print("无 badcase，全部通过 ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
