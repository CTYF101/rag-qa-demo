"""
文档切块（chunking）：把长文档切成带重叠的小片段，供检索使用。

为什么要切块：
1. 检索精度：一篇长文档里往往只有一小段和问题相关。整篇参与检索会被无关内容
   稀释相关性；切成小块后，能精准命中"就是这一段"。
2. 生成质量：塞给大模型的上下文越聚焦，答案越准、也越省 token。
3. 重叠（overlap）：相邻块保留一点重叠，避免答案正好被切在两块的接缝处而丢失。

切块策略（本 demo）：按句子边界累积，单块控制在 ~chunk_size 字符以内，
相邻块重叠 ~overlap 字符。每个块都记住它来自哪篇父文档（doc_id）与来源（source），
这样命中块后能溯源、也能在需要时回到父文档（父子块思想的雏形）。
"""

import re

# 中文/英文句子结束标点
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")


def split_sentences(text):
    """按句末标点切成句子，去掉空白句。"""
    parts = _SENT_SPLIT.split(text)
    return [s.strip() for s in parts if s and s.strip()]


def chunk_document(doc, chunk_size=120, overlap=30):
    """
    把一篇文档切成若干 chunk。
    doc: {id, question, text, source}
    返回: [{id, doc_id, question, text, source, chunk_index}, ...]

    短文档（不超过 chunk_size）直接作为单块返回，不强行切。
    """
    text = doc["text"]
    if len(text) <= chunk_size:
        return [_make_chunk(doc, text, 0)]

    sentences = split_sentences(text)
    chunks = []
    buf = ""
    for sent in sentences:
        if buf and len(buf) + len(sent) > chunk_size:
            chunks.append(_make_chunk(doc, buf, len(chunks)))
            # 保留尾部 overlap 字符作为下一块的开头，避免接缝丢信息
            buf = (buf[-overlap:] if overlap else "") + sent
        else:
            buf += sent
    if buf.strip():
        chunks.append(_make_chunk(doc, buf, len(chunks)))
    return chunks


def _make_chunk(doc, text, index):
    return {
        "id": f"{doc['id']}#c{index}",   # 块级唯一 id
        "doc_id": doc["id"],              # 指回父文档
        "question": doc.get("question", ""),
        "text": text.strip(),
        "source": doc["source"],
        "chunk_index": index,
    }


def chunk_all(docs, chunk_size=120, overlap=30):
    """把整个知识库的所有文档切块，拉平成一个 chunk 列表。"""
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
