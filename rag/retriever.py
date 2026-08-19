"""
混合检索：对每个候选文档同时算两种相关性得分，再用 ALPHA 融合。

对应产品设计策略「配置检索参数 α=0.6」：
    fused = ALPHA * dense + (1 - ALPHA) * sparse

- sparse（稀疏 / 字面）：BM25-lite。看「查询词在文档里出现得多不多」，
  擅长精确的关键词命中（如「公积金」「报销」）。
- dense（稠密 / 语义近似）：TF-IDF 向量的余弦相似度。看「整体用词是否接近」，
  比纯字面更能容忍换一种说法。

  ⚠️ 诚实说明：真实生产用神经网络 embedding 表达语义，这里用 TF-IDF 余弦作为
  「断网可跑的替身」，只为演示两路得分如何融合，不代表真实语义质量。

两路得分各自归一化到 [0,1] 后再融合，避免量纲不同导致某一路被淹没。
"""

import math
import numpy as np

from .tokenizer import tokenize


class HybridRetriever:
    def __init__(self, docs, alpha):
        """docs: [{id, question, text, source}, ...]；alpha: 融合权重。"""
        self.docs = docs
        self.alpha = alpha
        # 每篇「文档文本」= question + text，让标题词也参与匹配
        self._doc_tokens = [tokenize(d["question"] + " " + d["text"]) for d in docs]
        self._build_index()

    def _build_index(self):
        n = len(self.docs)
        # ── 文档频率 df：多少篇文档包含某个词 ──
        df = {}
        for toks in self._doc_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self._df = df
        self._n_docs = n
        # idf，用于 TF-IDF 与 BM25
        self._idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
        self._vocab = list(df.keys())
        self._vocab_idx = {t: i for i, t in enumerate(self._vocab)}

        # ── 稠密：预先算好每篇文档的 TF-IDF 向量（归一化）──
        self._doc_vecs = np.stack([self._tfidf_vec(toks) for toks in self._doc_tokens])

        # ── 稀疏：BM25 需要的文档长度信息 ──
        self._doc_len = np.array([len(toks) for toks in self._doc_tokens], dtype=float)
        self._avg_len = self._doc_len.mean() if n else 0.0

    def _tfidf_vec(self, tokens):
        """把一段 token 转成归一化的 TF-IDF 向量。"""
        vec = np.zeros(len(self._vocab), dtype=float)
        if not tokens:
            return vec
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        for t, c in tf.items():
            j = self._vocab_idx.get(t)
            if j is not None:
                vec[j] = (c / len(tokens)) * self._idf.get(t, 0.0)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _dense_scores(self, query_tokens):
        """稠密：查询向量与每篇文档向量的余弦相似度。"""
        q = self._tfidf_vec(query_tokens)
        if not q.any():
            return np.zeros(self._n_docs)
        return self._doc_vecs @ q  # 都已归一化，点积即余弦

    def _sparse_scores(self, query_tokens, k1=1.5, b=0.75):
        """稀疏：BM25 打分。"""
        scores = np.zeros(self._n_docs)
        q_set = set(query_tokens)
        for i, toks in enumerate(self._doc_tokens):
            if not toks:
                continue
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in q_set:
                if t not in tf:
                    continue
                idf = self._idf.get(t, 0.0)
                freq = tf[t]
                denom = freq + k1 * (1 - b + b * self._doc_len[i] / (self._avg_len or 1))
                s += idf * (freq * (k1 + 1)) / (denom or 1)
            scores[i] = s
        return scores

    @staticmethod
    def _normalize(arr):
        """把一组得分线性缩放到 [0,1]，便于两路融合。"""
        if not arr.any():
            return arr
        lo, hi = arr.min(), arr.max()
        if hi - lo < 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    def retrieve(self, query):
        """返回按融合分降序排列的候选。

        每个候选为 (doc, fused, dense_norm, sparse_norm, dense_raw)：
        - fused / dense_norm / sparse_norm：归一化后，用于「批次内排序」
        - dense_raw：未归一化的余弦相似度（[0,1] 绝对值），用于「越界拒答」判断，
          因为归一化会把当前批次最相关的一篇强行拉成 1.0，即使它其实不相关。
        """
        q_tokens = tokenize(query)
        dense_raw = self._dense_scores(q_tokens)          # 绝对余弦，保留
        dense = self._normalize(dense_raw)                # 归一化，仅用于排序融合
        sparse = self._normalize(self._sparse_scores(q_tokens))
        fused = self.alpha * dense + (1 - self.alpha) * sparse

        order = np.argsort(-fused)
        return [
            (self.docs[i], float(fused[i]), float(dense[i]),
             float(sparse[i]), float(dense_raw[i]))
            for i in order
        ]
