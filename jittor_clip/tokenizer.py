"""CLIP 的字节级 BPE 分词器（Python 和 NumPy，不依赖推理框架）。

逻辑与 OpenAI ``clip/simple_tokenizer.py`` 及 ``clip/clip.py`` 的 ``tokenize``
一致：文本清洗（可选 ftfy 修复乱码 + HTML 反转义）-> 小写 -> 正则切词 ->
UTF-8 字节映射为可打印 Unicode 字符 -> BPE 合并 -> 加 ``<|startoftext|>`` 和
``<|endoftext|>`` -> 右侧补 0 到固定上下文长度。

与参考实现的差异：
    * 不依赖 torch：``tokenize`` 返回 ``numpy.ndarray``（形状 ``[N, context_length]``，
      dtype int64），调用 TextEncoder 前用 jt.array 转为 Jittor 张量。
    * ftfy 为可选依赖，未安装时跳过乱码修复。
    * 优先使用 ``regex`` 包（支持 ``\\p{L}``）；未安装时退回标准库 ``re`` 的
      近似切词规则。
    * 词表文件路径不再写死在 OpenAI 的 clip 目录，可由参数、环境变量
      ``CLIP_BPE_PATH`` 或本包目录下的 ``bpe_simple_vocab_16e6.txt.gz`` 提供。
"""

# Adapted from https://github.com/openai/CLIP/blob/main/clip/simple_tokenizer.py
# Copyright (c) 2021 OpenAI. MIT License (see LICENSE in the repository root).

import gzip
import html
import os
import re as _stdlib_re
from functools import lru_cache
from itertools import islice
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:  # 可选：支持 \p{L} 等 Unicode 属性
    import regex as re
except ImportError:  # pragma: no cover - 取决于环境
    re = _stdlib_re

try:  # 可选：修复 mojibake（参考实现默认调用）
    import ftfy
except ImportError:  # pragma: no cover - 取决于环境
    ftfy = None


#: 词表文件环境变量名
BPE_PATH_ENV = "CLIP_BPE_PATH"
#: 默认词表文件名（需由使用者自行提供，不随本仓库分发）
_BPE_FILENAME = "bpe_simple_vocab_16e6.txt.gz"
# 词表包含两套字节符号、合并规则及两个特殊词。
_NUM_MERGES = 49408 - 2 * 256 - 2


def default_bpe() -> str:
    """定位 BPE 词表文件：环境变量优先，其次本模块同目录。"""
    env_path = os.environ.get(BPE_PATH_ENV)
    path = env_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), _BPE_FILENAME)
    if os.path.isfile(path):
        return path
    raise FileNotFoundError(
        f"找不到 CLIP BPE 词表 {path}；请设置环境变量 {BPE_PATH_ENV} "
        "指向 bpe_simple_vocab_16e6.txt.gz")


@lru_cache()
def bytes_to_unicode() -> Dict[int, str]:
    """UTF-8 字节值 -> 可打印 Unicode 字符的可逆映射（与 GPT-2/CLIP 相同）。"""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


def get_pairs(word) -> set:
    """返回单词（符号元组）中所有相邻符号对。"""
    return set(zip(word, word[1:]))


def basic_clean(text: str) -> str:
    """修复 mojibake（若 ftfy 可用）、两次 HTML 反转义并去除首尾空白。"""
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    """把连续空白折叠为单个空格并去除首尾空白。"""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class SimpleTokenizer:
    """CLIP 字节级 BPE 分词器，接口贴近 OpenAI ``SimpleTokenizer``。"""

    def __init__(self, bpe_path: Optional[str] = None):
        if bpe_path is None:
            bpe_path = default_bpe()
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        with gzip.open(bpe_path, "rt", encoding="utf-8") as f:
            # 跳过版本行，只读 CLIP 用到的规则。缺行会导致两个特殊 ID 偏移。
            merges = [tuple(line.split()) for line in islice(f, 1, _NUM_MERGES + 1)]
        if len(merges) != _NUM_MERGES or any(len(pair) != 2 for pair in merges):
            raise ValueError(f"CLIP BPE 词表需要 {_NUM_MERGES} 条有效合并规则")

        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = {token: i for i, token in enumerate(vocab)}
        if len(self.encoder) != len(vocab):
            raise ValueError("CLIP BPE 词表包含重复符号")
        self.decoder = dict(enumerate(vocab))
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.cache = {
            "<|startoftext|>": "<|startoftext|>",
            "<|endoftext|>": "<|endoftext|>",
        }
        # 与参考实现相同的切词正则；regex 不可用时用标准库等价近似。
        if re is _stdlib_re:
            self.pat = re.compile(
                r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"""
                r"""[^\W\d_]+|\d|(?:[^\s\w]|_)+""",
                re.IGNORECASE | re.UNICODE,
            )
        else:
            self.pat = re.compile(
                r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"""
                r"""[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
                re.IGNORECASE,
            )

    @property
    def sot_token(self) -> int:
        return self.encoder["<|startoftext|>"]

    @property
    def eot_token(self) -> int:
        return self.encoder["<|endoftext|>"]

    def bpe(self, token: str) -> str:
        """对单个 token 做 BPE 合并，返回以空格分隔的符号串。"""
        if token in self.cache:
            return self.cache[token]
        word: Tuple[str, ...] = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_pairs(word)
        if not pairs:
            return token + "</w>"

        while True:
            # 选择 ranks 最小（最早出现）的相邻符号对；不存在的对 rank 视为无穷大。
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def encode(self, text: str) -> List[int]:
        """把一段文本编码为 BPE token id 列表（不含 SOT/EOT）。"""
        bpe_tokens: List[int] = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in self.pat.findall(text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token]
                              for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def decode(self, tokens: Sequence[int]) -> str:
        """把 token id 列表还原为文本（``</w>`` 还原为空格）。"""
        text = "".join(self.decoder[int(token)] for token in tokens)
        text = bytearray(self.byte_decoder[c] for c in text).decode("utf-8", errors="replace")
        return text.replace("</w>", " ")

    def tokenize(self, texts: Union[str, Sequence[str]], context_length: int = 77,
                 truncate: bool = False) -> np.ndarray:
        """把字符串或字符串列表编码为 ``[N, context_length]`` 的 int64 数组。

        每个序列为 ``[SOT] + encode(text) + [EOT]``，右侧补 0。超过
        ``context_length`` 时：``truncate=True`` 截断并把最后一位替换为 EOT，
        否则抛 ``RuntimeError``（与 OpenAI ``clip.tokenize`` 行为一致）。
        """
        if isinstance(texts, str):
            texts = [texts]
        if context_length < 1:
            raise ValueError("context_length 必须为正数")
        all_tokens = [[self.sot_token] + self.encode(text) + [self.eot_token]
                      for text in texts]
        result = np.zeros((len(all_tokens), context_length), dtype=np.int64)
        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = self.eot_token
                else:
                    raise RuntimeError(
                        f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = np.asarray(tokens, dtype=np.int64)
        return result


#: 别名，便于在别处按 Tokenizer 名称引用
Tokenizer = SimpleTokenizer


def tokenize(texts: Union[str, Sequence[str]], context_length: int = 77,
             truncate: bool = False, bpe_path: Optional[str] = None) -> np.ndarray:
    """模块级便捷函数，等价于 ``SimpleTokenizer(bpe_path).tokenize(...)``。"""
    return SimpleTokenizer(bpe_path=bpe_path).tokenize(texts, context_length, truncate)
