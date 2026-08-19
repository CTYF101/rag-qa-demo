"""
分词器：把文本切成词元(token)，供检索算法统计词频。

为什么用字符 bigram 而不是 jieba：
本 demo 要求断网零安装，不引入分词库。中文用「相邻两字」组成的 bigram
（如「报销流程」→ 报销/销流/流程）近似词，配合单字，足以在小知识库上
体现检索效果。英文/数字按空白和大小写边界切成词。

生产环境应换成 jieba 等专业分词，这里的实现只为演示检索逻辑。
"""

import re

_EN_TOKEN = re.compile(r"[a-zA-Z0-9]+")
_CJK = re.compile(r"[一-鿿]")


def tokenize(text):
    """把文本切成 token 列表：英文词 + 中文单字 + 中文相邻 bigram。"""
    if not text:
        return []
    text = text.lower()
    tokens = []

    # 英文/数字词
    tokens.extend(_EN_TOKEN.findall(text))

    # 中文：单字 + 相邻 bigram
    cjk_chars = _CJK.findall(text)
    tokens.extend(cjk_chars)
    for i in range(len(cjk_chars) - 1):
        tokens.append(cjk_chars[i] + cjk_chars[i + 1])

    return tokens
