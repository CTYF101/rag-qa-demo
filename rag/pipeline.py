"""
RAG 主链路编排：先检索 → 重排 → 拒答判断 → 抽取式作答 → 答案+来源绑定。

这一个文件把一套企业知识库问答系统的产品机制串成完整闭环：
    先检索后生成、越界即拒答、答案正文+引用来源绑定、不确定不生成。
"""

import json

import config
from .retriever import HybridRetriever
from .reranker import rerank
from .generator import generate
from .chunker import chunk_all


class RagPipeline:
    def __init__(self, kb_path=None, alpha=None, top_k=None, reject_threshold=None):
        self.alpha = config.ALPHA if alpha is None else alpha
        self.top_k = config.RERANK_TOP_K if top_k is None else top_k
        self.reject_threshold = (
            config.REJECT_THRESHOLD if reject_threshold is None else reject_threshold
        )
        self.reject_margin_ratio = getattr(config, "REJECT_MARGIN_RATIO", 1.0)
        with open(kb_path or config.KB_PATH, "r", encoding="utf-8") as f:
            self.docs = json.load(f)["docs"]
        # 切块：检索在 chunk 粒度进行（长文档切成小段，短文档保持整段）。
        # 每个 chunk 仍带 id/source，命中即可溯源，doc_id 可回到父文档。
        self.chunks = chunk_all(
            self.docs,
            getattr(config, "CHUNK_SIZE", 120),
            getattr(config, "CHUNK_OVERLAP", 30),
        )
        self.retriever = HybridRetriever(self.chunks, self.alpha)

    def answer(self, query, skip_generation=False):
        """
        返回一个结构化结果：
        {
          rejected: bool,          # 是否越界拒答
          answer: str|None,        # 命中时的答案正文
          sources: [...],          # 答案对应的来源（可溯源）
          top_score: float,        # TOP1 精排分（用于解释拒答）
          candidates: [...]        # TOP_K 候选（透明展示检索过程）
        }
        skip_generation=True 时跳过大模型调用（评估用，避免限流、保证确定性）。
        """
        if not query or not query.strip():
            return self._empty("空问题")

        # 1) 先检索（粗排）
        retrieved = self.retriever.retrieve(query)
        # 2) 重排（精排 + 截断 TOP_K）
        reranked = rerank(query, retrieved, self.top_k)

        candidates = [
            {
                "id": c["doc"]["id"],
                "question": c["doc"]["question"],
                "score": round(c["score"], 4),
                "dense": round(c["dense"], 4),
                "sparse": round(c["sparse"], 4),
                "dense_raw": round(c["dense_raw"], 4),
            }
            for c in reranked
        ]

        # 越界拒答用「绝对余弦分 dense_raw」而非归一化融合分：
        # 归一化会把批次内最相关的一篇强行拉成 1.0，即便它并不相关，
        # 导致越界问题也被抬成高分。绝对余弦分才真实反映「到底有多像」。
        top_relevance = reranked[0]["dense_raw"] if reranked else 0.0
        second_relevance = reranked[1]["dense_raw"] if len(reranked) > 1 else 0.0
        top_score = reranked[0]["score"] if reranked else 0.0

        # margin 判据：TOP1 是否显著甩开 TOP2。真命中时 TOP1 断层领先；
        # 越界时二者都低且接近。二者接近（比值不足）→ 判为「谁都不够像」→ 拒答。
        margin_ok = top_relevance >= second_relevance * self.reject_margin_ratio

        # 3) 越界拒答：绝对相关性低于阈值，或 TOP1 未显著领先 TOP2 → 拒答不硬答
        if not reranked or top_relevance < self.reject_threshold or not margin_ok:
            reason = "低于绝对相关阈值" if top_relevance < self.reject_threshold else "TOP1 未显著领先 TOP2（疑似字面偶然重叠）"
            return {
                "rejected": True,
                "answer": None,
                "sources": [],
                "top_score": round(top_score, 4),
                "top_relevance": round(top_relevance, 4),
                "second_relevance": round(second_relevance, 4),
                "candidates": candidates,
                "message": f"该问题超出知识库覆盖范围（{reason}），已转人工处理（不确定不生成）。",
            }

        # 4) 命中 → 作答（真调 Claude，失败降级抽取）+ 来源绑定
        primary = reranked[0]["doc"]
        top_doc_id = primary.get("doc_id", primary["id"])  # chunk 回指父文档
        if skip_generation:
            answer, mode = None, "skipped"
        else:
            answer, primary, mode = generate(query, reranked)
        # 来源：TOP1 主来源，附带其余「绝对相关性达标」的候选，均可溯源
        sources = [{
            "id": primary["id"],
            "source": primary["source"],
            "snippet": primary["text"],
        }]
        for c in reranked[1:]:
            if c["dense_raw"] >= self.reject_threshold:
                sources.append({
                    "id": c["doc"]["id"],
                    "source": c["doc"]["source"],
                    "snippet": c["doc"]["text"][:40] + "…",
                })

        return {
            "rejected": False,
            "answer": answer,
            "mode": mode,
            "top_doc_id": top_doc_id,
            "sources": sources,
            "top_score": round(top_score, 4),
            "top_relevance": round(top_relevance, 4),
            "candidates": candidates,
        }

    def _empty(self, reason):
        return {
            "rejected": True, "answer": None, "sources": [],
            "top_score": 0.0, "candidates": [], "message": reason,
        }
