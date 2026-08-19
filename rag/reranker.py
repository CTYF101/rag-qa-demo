"""
重排（Rerank）：对检索出的候选做二次排序，并截断到 TOP_K。

对应产品设计策略「开启 Rerank 取 TOP3」。

真实生产的 rerank 通常是一个专门的 cross-encoder 模型，把「查询-文档」成对
输入、输出更精细的相关性分。本 demo 数据量小、无模型，rerank 简化为：
在融合分基础上，给「问题标题命中查询词」的候选一点加成，再取前 TOP_K。
这保留了 rerank 的产品语义——检索是粗排、rerank 是精排——而不夸大成模型能力。
"""

from .tokenizer import tokenize


def rerank(query, retrieved, top_k):
    """
    retrieved: retriever.retrieve() 的输出 [(doc, fused, dense, sparse), ...]
    返回精排后的前 top_k：[{doc, score, dense, sparse, base}, ...]
    """
    q_tokens = set(tokenize(query))
    reranked = []
    for doc, fused, dense, sparse, dense_raw in retrieved:
        title_tokens = set(tokenize(doc["question"]))
        overlap = len(q_tokens & title_tokens)
        # 标题命中加成：每个命中词 +0.03，最多加到 +0.15，作为精排微调
        boost = min(0.15, 0.03 * overlap)
        reranked.append({
            "doc": doc,
            "base": fused,
            "score": fused + boost,
            "dense": dense,
            "sparse": sparse,
            "dense_raw": dense_raw,   # 绝对余弦，透传给拒答判断
        })
    reranked.sort(key=lambda x: -x["score"])
    return reranked[:top_k]
