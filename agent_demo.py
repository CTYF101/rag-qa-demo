#!/usr/bin/env python3
"""
路 B：把「固定流水线」进化成「Agent」——控制权从你的代码交给模型。

对比 run.py（workflow）：
  run.py    先检索→再生成，顺序是你代码写死的，模型只是被调用的一环。
  本文件    只把问题丢给模型 + 告诉它有个检索工具，
            由「模型自己」决定要不要检索、检索几次、何时收工。控制权在模型。

调模型方式完全沿用 rag/llm_client.py：手写 httpx 打 API + 同一套环境变量凭证。
不装任何 SDK。和现在唯一的差别：请求里多传一个 tools 参数、多接一次 tool_use 回调。

运行前提：ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_DEFAULT_OPUS_MODEL
         三个环境变量已配好（就是 llm_client.py 用的那三个）。
用法：   python agent_demo.py
"""

import os
import json
import time
import httpx

from rag.pipeline import RagPipeline

pipe = RagPipeline()   # 启动时建好索引

# ① 给模型看的「说明书」= 描述 + 参数 schema。不含函数体，模型永远看不到你的代码。
TOOLS = [{
    "name": "search_kb",
    "description": "检索企业知识库，返回相关资料片段与来源；超出知识库范围会拒答，绝不编造。查询政策/说明/操作类问题时使用。",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要检索的问题"}
        },
        "required": ["query"],
    },
}]


# ② 真正执行工具的函数。模型看不到它，由下面 ④ 的循环接住 tool_use 后来调。
def run_tool(name, args):
    if name == "search_kb":
        r = pipe.answer(args["query"], skip_generation=True)   # 复用检索，不在工具内生成
        if r["rejected"]:
            return r.get("message", "知识库中没有足够相关的资料。")
        return json.dumps(
            [{"内容": s["snippet"], "来源": s["source"]} for s in r["sources"]],
            ensure_ascii=False,
        )
    return f"未知工具：{name}"


# ③ 调模型：和 llm_client.py 同款 httpx + 环境变量，只多传一个 tools 参数。
#    内置指数退避重试：和 llm_client.py 一样扛 429/超时（本机代理会限流）。
def call_model(messages, max_retry=5):
    base = os.environ["ANTHROPIC_BASE_URL"].rstrip("/")
    token = os.environ["ANTHROPIC_AUTH_TOKEN"]
    model = os.environ["ANTHROPIC_DEFAULT_OPUS_MODEL"]
    headers = {
        "x-api-key": token,
        "authorization": "Bearer " + token,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": model,
        "max_tokens": 500,
        "system": "你是企业知识库助手。需要事实信息时调用 search_kb 检索，只依据检索到的资料回答，资料不足就如实说无法确定，不要编造。",
        "tools": TOOLS,                 # ← 相比 llm_client.py，多的就是这一行
        "messages": messages,
    }
    delay = 3.0
    for attempt in range(1, max_retry + 1):
        r = httpx.post(base + "/v1/messages", headers=headers, json=body, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and attempt < max_retry:   # 限流：退避后重试
            print(f"  (429 限流，第{attempt}次，{delay:.0f}s 后重试…)")
            time.sleep(delay)
            delay *= 2                                       # 指数退避
            continue
        r.raise_for_status()
    raise RuntimeError("重试耗尽仍失败")


# ④ Agent 循环：控制权交给模型。它自己决定调不调、调几次，直到不再要工具才收工。
def agent(question):
    messages = [{"role": "user", "content": question}]
    while True:
        resp = call_model(messages)
        messages.append({"role": "assistant", "content": resp["content"]})

        if resp.get("stop_reason") != "tool_use":      # 模型不再要工具 → 结束
            return "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")

        # 模型主动回头调你的工具（可能一次调多个）
        tool_results = []
        for b in resp["content"]:
            if b.get("type") == "tool_use":
                print(f"[模型决定调用] {b['name']} 参数={b['input']}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": b["id"],
                    "content": run_tool(b["name"], b["input"]),
                })
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    q = input("问题: ")
    print("\n最终答案:\n" + agent(q))
