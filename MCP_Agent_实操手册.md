# 把 RAG 做成「工具 / MCP Server / Agent」——实操落地手册

> 写给回家换电脑、或换个人（含新的 AI 助手）能直接接着干的人。
> 你已经懂逻辑了，这份文档只讲**你的手要做什么**：敲什么命令、改什么文件、看到什么才算成功。
> 全程只新增 2 个文件，**不改动**原 RAG 项目任何代码。

---

## 0. 先用一句话对齐我们在干嘛

你原来的 RAG demo（`run.py`）是这样跑的：**你的代码先检索、再调大模型生成**——顺序是你写死的，大模型只是被你调用的一个零件。这叫 **workflow（固定流水线）**。

今天做两件「进化」，本质都是**把控制权从你的代码交给大模型**，让大模型自己决定「要不要来调你的检索」：

| 代号 | 做成什么 | 一句话 | 对应文件 |
|---|---|---|---|
| **路 A** | **MCP Server** | 把检索包成一个标准「工具」，挂到 Claude Desktop 等软件里，让它们的大模型来调 | `rag_mcp_server.py` |
| **路 B** | **Agent 脚本** | 自己写个脚本，让大模型在一个循环里自主决定调你的检索、拿结果、再回答 | `agent_demo.py` |

**两条路里，你的 RAG 检索代码（`rag/` 目录）一行都不用改。** 新加的文件只是外面套的一层「壳」。

---

## 1. 几个词，钉死（面试也用得上）

这几个词你反复绕，这里用最准的说法钉死，别再混：

- **工具（Tool）**：一个能被大模型调用的能力。你的「检索」就是一个工具。**工具 = 里子（你的 `RagPipeline.answer`）+ 一段给大模型看的说明书**。
- **说明书**：就是工具的**描述（一句自然语言）+ 参数声明（收什么输入）**。⚠️ **大模型永远看不到你的函数代码，它只看这份说明书**，靠描述的语义决定要不要调、该传什么参数。
- **Server（服务器）**：装着一个或多个工具的**独立小程序**。你写的 `rag_mcp_server.py` 就是一个 Server，里面注册了 `search_kb` 这一个工具。（同一个 Server 里可以再加「查库存」等更多工具。）
- **Host（宿主）**：像 Claude Desktop 这种软件。它负责**决定要不要调用、卡权限、把工具清单喂给大模型**。
- **Client（客户端）**：**不是 JSON，是一段代码**。它活在 Host 内部，负责「Host ↔ 你的 Server」之间传消息（发握手、要工具清单、发调用请求、收结果）。**你不用写它**，Claude Desktop 内置了。
- **JSON-RPC**：Client 和 Server 之间传消息用的**格式**（长得像 JSON）。Client 是快递员，JSON 是快递面单——别再说「Client 是 JSON」。

> **只有路 A（MCP）才有 Host / Client / Server 这套角色。**
> 路 B（自己写脚本）里这套角色**整个不存在**——「接住大模型的调用请求、执行、把结果送回」这件事，路 A 是 Client 替你做，路 B 是你脚本里的 `while` 循环自己做。

---

## 2. 环境准备（换新电脑第一步做这个）

假设你已经把项目拷过来了，进入项目根目录（有 `run.py`、`config.py` 的那一层）。

### 2.1 装依赖
```bash
# 原项目依赖
pip install -r requirements.txt

# 路 A 额外需要 MCP SDK。⚠️ 一定要装 1.x 版本，2.x 改了写法会报错！
pip install "mcp<2"
```
> **为什么 pin `mcp<2`**：mcp 2.x 把 `FastMCP` 改名成了 `MCPServer`，API 变了，本项目和网上绝大多数教程都是 1.x 的 `FastMCP` 写法。装成 2.x 会报 `No module named 'mcp.server.fastmcp'`。

### 2.2 验证装好了
```bash
python -c "from mcp.server.fastmcp import FastMCP; print('MCP OK')"
```
看到 `MCP OK` 就行。

### 2.3 路 B 还需要 3 个环境变量（调大模型用）
路 B 要真调大模型，需要这三个（和原项目 `rag/llm_client.py` 用的是同一套）：
- `ANTHROPIC_BASE_URL`（API 地址）
- `ANTHROPIC_AUTH_TOKEN`（你的令牌）
- `ANTHROPIC_DEFAULT_OPUS_MODEL`（模型名）

检查在不在（PowerShell）：
```powershell
$env:ANTHROPIC_BASE_URL; $env:ANTHROPIC_DEFAULT_OPUS_MODEL
```
两行都有值就行（token 别打印出来）。**没有的话路 B 跑不了，但路 A 不受影响**（路 A 的检索是纯本地计算，不联网、不需要令牌）。

---

## 3. 路 A：把检索做成 MCP Server —— 每一步你要干什么

### Step A1　文件已经写好了
`rag_mcp_server.py` 已经在项目根目录。核心就这几行（你不用改）：
```python
from mcp.server.fastmcp import FastMCP
from rag.pipeline import RagPipeline

mcp = FastMCP("rag-kb")        # 这就是 Server 本身
_pipe = RagPipeline()          # 复用你的检索，启动时建好索引

@mcp.tool()                    # ← 这一行把下面的函数注册成一个「工具」
def search_kb(query: str) -> str:
    """检索企业知识库……（这段 docstring 就是给大模型看的「说明书/描述」）"""
    result = _pipe.answer(query, skip_generation=True)   # 只检索，不在工具里生成
    ...

if __name__ == "__main__":
    mcp.run()                  # 用 stdio 方式跑（本地子进程，不联网）
```
> **关键设计**：`skip_generation=True` 表示这个工具**只做检索、不生成答案**。因为生成交给宿主（Claude Desktop 里的大模型）自己做。这就是那句面试话术——**「我把 RAG 的 R（检索）做成标准工具，G（生成）交还给宿主模型」**。

### Step A2　本地自测（不接任何软件，先确认 Server 是好的）
项目根目录下运行：
```bash
python -m mcp dev rag_mcp_server.py
```
它会开一个网页版调试器（Inspector）。在里面：
1. 点 **List Tools** → 应该看到 `search_kb`，以及它的描述和参数。
2. 在 `search_kb` 里输入 `query = 如何重置登录密码` → 点 **Call** → 应返回一段带「来源」的资料。

**能看到工具、能调出结果，就证明 Server 完全正常。** 后面接哪个软件都一样。

> 如果不想开网页调试器，也可以用命令行验证（本项目已验证通过）：把 Server 当子进程拉起来，走一遍握手 → 要清单 → 调用。脚本见本文档末尾「附录：命令行验证 Server」。

### Step A3　挂到 Claude Desktop（可选，需要先装 Claude 桌面版）

> 本机目前**没装 Claude Desktop**。如果你要用这一步，先去 claude.ai 下载安装桌面版；没装就跳过——上面 A2 已经证明 Server 是好的。

1. 找到配置文件（不存在就新建）：
   - Windows：`%APPDATA%\Claude\claude_desktop_config.json`
   - Mac：`~/Library/Application Support/Claude/claude_desktop_config.json`
2. 填入下面内容（**三处路径改成你自己电脑的实际路径**）：
```json
{
  "mcpServers": {
    "rag-kb": {
      "command": "你的python绝对路径",
      "args": ["你的项目根目录\\rag_mcp_server.py"],
      "cwd": "你的项目根目录"
    }
  }
}
```
   - `command`：你装了 mcp 的那个 python 的绝对路径。查法：`python -c "import sys; print(sys.executable)"`
   - `args`：`rag_mcp_server.py` 的绝对路径。
   - `cwd`：**必须填项目根目录**，否则 `config.py` 里 `KB_PATH = "knowledge_base/docs.json"` 这个相对路径会找不到知识库。
   - Windows 路径要用双反斜杠 `\\`。
3. **完全退出** Claude Desktop（托盘图标右键 → 退出，不是关窗口），再重新打开。
4. 打开后，对话框旁应出现「工具/ 锤子」图标。问一个知识库里的问题（比如「怎么重置密码」），看它是否自动调用 `search_kb` 并带来源回答。

### Step A4　最容易踩的坑（一定要知道）
- **绝对不能在 Server 代码里 `print()`**：stdio 方式下，Host 和 Server 靠「标准输出」传 JSON 消息。你 `print` 任何东西都会污染这条管道，导致连接直接崩。要打日志就用 `logging`（它走另一条通道 stderr）。本项目已遵守。
- **路径错**：`command` 指到了没装 mcp 的 python、或 `cwd` 没填 → 报找不到模块 / 找不到知识库。
- 排错看日志：`%APPDATA%\Claude\logs\` 下的 `mcp*.log`。

---

## 4. 路 B：进化成 Agent —— 每一步你要干什么

### Step B1　文件已经写好了
`agent_demo.py` 已经在项目根目录。它就做四件事：
1. **准备说明书**（`TOOLS`）：告诉大模型有个 `search_kb` 工具、收一个 `query`。
2. **准备执行函数**（`run_tool`）：真正调你的检索。大模型看不到它。
3. **调大模型**（`call_model`）：和你 `llm_client.py` 一模一样的写法，**只多传了一个 `tools` 参数**。
4. **Agent 循环**（`agent`）：把问题丢给大模型 → 如果它说「我要调工具」，就执行并把结果送回 → 直到它给出最终答案。**这个循环就是 agent 的灵魂——控制权在大模型手里。**

### Step B2　跑它
项目根目录下：
```bash
python agent_demo.py
```
然后输入一个问题，比如 `登录密码忘了怎么办？`

### Step B3　你会看到什么（这就是成功的样子）
```
[模型决定调用] search_kb 参数={'query': '登录密码忘记 如何找回或重置'}
根据知识库资料，登录密码忘记时可以这样处理：
... (基于检索资料生成的答案) ...
> 来源：员工手册/账号与登录.md#重置密码
```
**第一行 `[模型决定调用]` 就是「大模型自主决定调用你的代码」的实证**：你没让它检索，是它自己判断出要检索、还自己改写了检索词。这就是 agent 和 workflow 的根本区别。

> 若看到 `(429 限流，第N次…)`：是本机 API 代理限流了，脚本会自动退避重试，等几秒即可。这份代码已内置和 `llm_client.py` 同款的指数退避重试。

---

## 5. Workflow vs Agent —— 一张表看懂你做了什么进化

| | `run.py`（原来，workflow） | `agent_demo.py`（现在，agent） |
|---|---|---|
| 谁决定「要检索」 | **你的代码写死**：先检索后生成 | **大模型自己判断** |
| 检索调几次 | 固定一次 | 大模型说了算，可 0 次、可多次 |
| 大模型的角色 | 被你调用的一个零件 | 掌握控制权的决策者 |
| 性质 | Workflow / Pipeline | **Agent** |

**「把控制权从代码交给模型」——这一句就是你这条工作线最硬的产品叙事，也是面试「你怎么理解 Agent」的最佳答法。**

---

## 6. 一个诚实的细节：纯检索工具只剩「一道防幻觉闸」

你原 demo 有**两道防幻觉闸**：
- **闸 1｜检索拒答**（调模型前）：`pipeline.py` 里判断 TOP1 绝对相关分 < 0.18 就拒答。
- **闸 2｜生成防幻觉**（调模型时）：`llm_client.py` 的 system prompt 强制「只依据资料答，没有就说不知道」。

做成「纯检索工具」（`skip_generation=True`）后，工具本身**只剩闸 1**。所以像「预测股票」这种能骗过 0.18 阈值的 badcase，工具会漏返回一条不相关资料。

**这不是 bug，是产品权衡，而且是绝佳面试素材**：闸 2 被**搬到了宿主侧**——路 A 由 Claude Desktop 的大模型承担，路 B 由 `agent_demo.py` 里那句 system prompt（「资料不足就说无法确定」）承担。**「生成交还宿主」= 「第二道防幻觉闸也交还宿主」**，是同一件事的两面。

---

## 7. 回家 / 换人接手，照这个顺序做

1. 读本文档第 0、1 节，对齐「在干嘛」和几个词。
2. 按第 2 节装依赖（**记得 `pip install "mcp<2"`**）。
3. 先跑**路 B**（第 4 节）：最快看到「大模型自主调用」的画面，只要 3 个环境变量在就行。
4. 再跑**路 A** 的本地自测（第 3 节 A2）：`python -m mcp dev rag_mcp_server.py`，确认 Server 好用。
5. 有 Claude Desktop 再做 A3 挂载；没有就跳过。

---

## 附录：命令行验证 Server（不用网页调试器 / 不用 Claude Desktop）

把下面存成 `check_server.py` 放项目根目录，`python check_server.py` 运行。它扮演 Client，走一遍握手 → 要清单 → 调用，本项目已验证可跑通：

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import sys

async def main():
    params = StdioServerParameters(command=sys.executable, args=["rag_mcp_server.py"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                       # 1) 握手
            tools = await session.list_tools()               # 2) 要工具清单
            for t in tools.tools:
                print("工具:", t.name, "|", t.description)
            r = await session.call_tool("search_kb", {"query": "如何重置登录密码"})  # 3) 调用
            print(r.content[0].text)

asyncio.run(main())
```
> 这个脚本里的 `ClientSession` 对象**就是 Client 的实体**——它不是 JSON，是一段维护连接、负责发消息的代码。Claude Desktop 内部就是帮你跑这么一段。
