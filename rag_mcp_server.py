#!/usr/bin/env python3
"""
路 A：把 RAG 检索能力包成一个 MCP Server（挂到 Claude Desktop 等宿主）。

这一层是「壳」：里子（检索/重排/拒答/绑来源）全部复用 rag/ 现有代码，一行不改。
本文件只做一件事——把 RagPipeline 的检索能力注册成一个「工具」，让宿主模型能调。

设计要点（对应面试话术）：
- 只暴露「检索」（skip_generation=True）→ 把 RAG 的 R 做成标准工具，
  G（生成）交还宿主模型自己做。工具里不再调 Claude。
- 工具的 docstring = 唯一给模型看的「说明书」，模型靠它的语义决定调不调。
- 拒答（pipeline 内的绝对分阈值）在生成之前就跑，所以这个工具天生「会拒答」。

⚠️ stdio 传输铁律：Host 和 Server 靠 stdout 传 JSON，
   本文件绝不能 print() 到 stdout，否则污染协议管道导致连接崩溃。要日志用 logging。
"""

import json
import logging

from mcp.server.fastmcp import FastMCP
from rag.pipeline import RagPipeline

logging.basicConfig(level=logging.INFO)  # 日志走 stderr，不污染 stdout 协议管道

mcp = FastMCP("rag-kb")        # 这就是「Server」本身
_pipe = RagPipeline()          # 启动时建好索引，常驻内存复用


@mcp.tool()
def search_kb(query: str) -> str:
    """检索企业知识库，返回最相关的资料片段与来源；若问题超出知识库覆盖范围会明确说明，绝不编造。查询政策/说明/操作类问题时使用。"""
    result = _pipe.answer(query, skip_generation=True)   # 只检索，不在工具内生成
    if result["rejected"]:
        return result.get("message", "知识库中没有足够相关的资料。")
    payload = [{"内容": s["snippet"], "来源": s["source"]} for s in result["sources"]]
    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()                  # 默认 stdio 传输（本地子进程，不联网）
