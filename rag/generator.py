"""
作答生成：优先真调 Claude 基于检索资料作答；失败则降级为抽取式。

两条路径对应产品设计策略「降级链路通畅」：
- 正常：把 TOP 命中片段交给 Claude，让它基于资料组织自然语言答案（真 RAG 生成）。
- 降级：大模型不可用（断网/限流耗尽）时，直接返回命中原文，保证系统仍可用、
  且答案仍来自知识库、不编造。

无论走哪条，答案都锚定在检索到的资料上 —— 呼应「检索工具而非生成工具」的定位。
"""

from . import llm_client


def generate(query, reranked):
    """
    reranked: reranker.rerank() 输出（已按精排分降序、已截断 TOP_K）。
    返回 (answer_text, primary_doc, mode)
      mode = "llm"（真大模型）或 "extractive"（降级抽取）
    """
    primary = reranked[0]["doc"]
    passages = [{"text": c["doc"]["text"], "source": c["doc"]["source"]} for c in reranked]

    try:
        answer = llm_client.generate(query, passages)
        if answer:
            return answer, primary, "llm"
        # 空回复也当失败降级
        return primary["text"], primary, "extractive"
    except llm_client.LLMError:
        # 大模型不可用 → 降级抽取式，系统不中断
        return primary["text"], primary, "extractive"
