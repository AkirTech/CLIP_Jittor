"""文本端（C）：ViT-B/32 文本编码器，返回未归一化的投影特征。"""

import jittor as jt
from jittor import nn

from .transformer import Transformer


# ViT-B/32 文本塔默认超参
DEFAULT_VOCAB_SIZE = 49408
DEFAULT_WIDTH = 512
DEFAULT_LAYERS = 12
DEFAULT_HEADS = 8
DEFAULT_CONTEXT_LENGTH = 77
DEFAULT_OUTPUT_DIM = 512


def causal_mask(length):
    """加到 attention logits 上：可见位置为 0，未来位置为负无穷，不屏蔽对角线。"""
    if length < 1:
        raise ValueError("文本序列长度必须为正数")
    positions = jt.arange(length)
    future = positions.reshape(1, length) > positions.reshape(length, 1)
    # 用 where 而非乘以 -inf，避免 0 * -inf 产生 NaN。
    return jt.where(future, float("-inf"), 0.0)


class TextEncoder(nn.Module):
    """输入整数 Token ID [N, context_length]，输出 [N, output_dim]。

    参数名与 OpenCLIP 文本塔一致。logit_scale 和 L2 归一化由整模 CLIP 管理。
    """

    def __init__(self, vocab_size: int = DEFAULT_VOCAB_SIZE,
                 width: int = DEFAULT_WIDTH,
                 layers: int = DEFAULT_LAYERS,
                 heads: int = DEFAULT_HEADS,
                 context_length: int = DEFAULT_CONTEXT_LENGTH,
                 output_dim: int = DEFAULT_OUTPUT_DIM):
        super().__init__()
        if vocab_size <= 0 or width <= 0 or context_length <= 0 or output_dim <= 0:
            raise ValueError("vocab_size、width、context_length、output_dim 必须为正数")
        self.vocab_size = vocab_size
        self.width = width
        self.layers = layers
        self.heads = heads
        self.context_length = context_length
        self.output_dim = output_dim

        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = jt.randn((context_length, width)) * 0.01
        self.transformer = Transformer(width, layers, heads)
        self.ln_final = nn.LayerNorm(width)
        # OpenCLIP 的投影矩阵为 [width, output_dim]，直接右乘。
        self.text_projection = jt.randn((width, output_dim)) * (width ** -0.5)

    def _encode_sequence(self, token_ids, *, short_text=None):
        """始终接收完整 ID，选用短序列时只计算公共补零列之前的特征。"""
        if token_ids.ndim != 2:
            raise ValueError("token_ids 应为 [N, context_length] 的二维张量")
        if str(token_ids.dtype) not in ("int32", "int64"):
            raise TypeError("token_ids 必须为 int32 或 int64")
        length = token_ids.shape[1]
        if length != self.context_length:
            raise ValueError(
                f"token 序列长度应为 context_length={self.context_length}，实际为 {length}")

        positions = self.positional_embedding
        if short_text is not None:
            # EOT 非零，正文中也可能出现 ID 0，不能用非零元素个数作为长度。
            ends = jt.where(token_ids != 0, jt.arange(length) + 1, 0)
            required = int(ends.max().item())
            if short_text == "auto":
                short_text = required
            if type(short_text) is not int or not 2 <= short_text <= length:
                raise ValueError(f"文本计算长度应为 2 到 {length} 之间的整数")
            if short_text < required:
                raise ValueError(f"指定长度 {short_text} 不足，本批提示词至少需要 {required} 个位置")
            length = short_text
            token_ids = token_ids[:, :length]
            positions = positions[:length]

        x = self.token_embedding(token_ids) + positions
        # 掩码不注册为参数，保持与 OpenCLIP 的 state_dict 一致。
        x = self.transformer(x, mask=causal_mask(length))
        return self.ln_final(x)

    def execute(self, token_ids, *, short_text=None):
        x = self._encode_sequence(token_ids, short_text=short_text)
        # CLIP 词表中 EOT 的 ID 最大。jt.argmax 返回 (索引, 值)。
        eot_pos = jt.argmax(token_ids, dim=1)[0]
        pooled = x[jt.arange(token_ids.shape[0]), eot_pos]
        return jt.matmul(pooled, self.text_projection)
