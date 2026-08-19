"""
Claude 大模型客户端：把「问题 + 检索到的资料」发给 Claude，拿回基于资料的答案。

设计要点：
1. 凭证全部从环境变量读取，代码里不出现任何 token —— 安全铁律。
2. 内置限流退避重试：外部 API 一定会遇到 429/超时，生产系统必须能扛。
3. 防幻觉：系统提示强制「只依据给定资料回答，资料没有就明说不知道」，
   这是 RAG 生成端的核心闸门，对应「不确定不生成」的设计原则。
"""

import os
import time
import json
import httpx


class LLMError(Exception):
    """调用大模型失败（重试耗尽 / 无凭证等），供上层决定是否降级。"""


def _endpoint():
    base = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
    model = os.environ.get("ANTHROPIC_DEFAULT_OPUS_MODEL", "")
    if not (base and token and model):
        raise LLMError("缺少 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / 模型名环境变量")
    return base, token, model


# 防幻觉系统提示：RAG 生成端的核心约束
SYSTEM_PROMPT = (
    "你是一个严格基于给定资料回答的企业问答助手。规则：\n"
    "1. 只能依据【参考资料】中的内容回答，禁止编造资料里没有的信息。\n"
    "2. 如果参考资料不足以回答问题，直接回答「根据现有资料无法确定」，不要猜测。\n"
    "3. 回答简洁准确，用中文，不要复述这些规则。"
)


def build_user_prompt(question, passages):
    """把检索到的资料片段拼成给模型的用户消息。"""
    blocks = []
    for i, p in enumerate(passages, 1):
        blocks.append(f"[资料{i}] (来源:{p['source']})\n{p['text']}")
    context = "\n\n".join(blocks) if blocks else "（无）"
    return f"【参考资料】\n{context}\n\n【问题】\n{question}"


def generate(question, passages, max_tokens=400, max_retry=4):
    """
    调 Claude 基于 passages 作答。
    passages: [{text, source}, ...]（检索+rerank 后的命中片段）
    返回答案字符串；失败抛 LLMError（由上层决定降级）。
    """
    base, token, model = _endpoint()
    url = base + "/v1/messages"
    headers = {
        "x-api-key": token,
        "authorization": "Bearer " + token,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": build_user_prompt(question, passages)}],
    }

    delay = 3.0
    last_err = None
    for attempt in range(1, max_retry + 1):
        try:
            r = httpx.post(url, headers=headers, json=body, timeout=60)
            if r.status_code == 200:
                data = r.json()
                # 响应 content 是分块列表，拼接所有 text 块
                parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
                return "".join(parts).strip()
            if r.status_code == 429:
                # 限流：退避后重试
                last_err = f"429 限流 (第{attempt}次)"
                time.sleep(delay)
                delay *= 2  # 指数退避
                continue
            # 其他错误：不重试
            raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
        except httpx.RequestError as e:
            last_err = f"网络异常: {e!r} (第{attempt}次)"
            time.sleep(delay)
            delay *= 2

    raise LLMError(f"重试 {max_retry} 次仍失败：{last_err}")
