"""两端共用层（B 主维护，C 评审）。复用结构，不共享参数实例。

布局约定（docs/workflow.md）：`Transformer.execute(x, mask=None)` 的输入与输出
均为 `[batch, length, width]`，`mask` 是 `[length, length]` 的加性注意力掩码
（-inf 表示不可见），`None` 表示全可见。参数名与 OpenCLIP 的 PyTorch 实现一致，
供 D 按原始 state_dict 键映射权重。
"""

from collections import OrderedDict

import jittor as jt
from jittor import nn


def quick_gelu(x):
    """与 OpenAI 权重匹配的激活函数，不要直接替换成标准 GELU。"""
    return x * jt.sigmoid(1.702 * x)


class QuickGELU(nn.Module):
    def execute(self, x):
        return quick_gelu(x)


class ResidualAttentionBlock(nn.Module):
    """pre-LN 残差块：x + attn(ln_1(x))，再 x + mlp(ln_2(x))。

    输入 `[batch, length, width]`；`mask` 为加性掩码 `[length, length]` 或 `None`。
    """

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.attn = jt.attention.MultiheadAttention(width, heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(width * 4, width)),
        ]))
        self.ln_2 = nn.LayerNorm(width)

    def execute(self, x, mask=None):
        h = self.ln_1(x)
        # 传入同一个张量对象，触发 MultiheadAttention 的自注意力路径。
        attn_out = self.attn(h, h, h, need_weights=False, attn_mask=mask)[0]
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """共享 Transformer，输入输出 `[batch, length, width]`，不加位置编码。

    残差块按接口约定输出 NLD（`[batch, length, width]`）；基线 PyTorch 检查点
    记录的是 LND（`[length, batch, width]`），采集逐层特征对比时需转置对齐。
    """

    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        if width <= 0 or layers < 1 or heads <= 0:
            raise ValueError("width、heads 必须为正数，layers 至少为 1")
        if width % heads != 0:
            raise ValueError("width 必须能被 heads 整除")
        self.width = width
        self.layers = layers
        self.heads = heads
        self.resblocks = nn.Sequential(
            *[ResidualAttentionBlock(width, heads) for _ in range(layers)]
        )

    def execute(self, x, mask=None):
        if x.ndim != 3 or x.shape[-1] != self.width:
            raise ValueError("Transformer 输入应为 [batch, length, width]")
        if mask is not None and (mask.ndim != 2 or tuple(mask.shape) != (x.shape[1], x.shape[1])):
            raise ValueError("注意力掩码应为 [length, length]")
        for block in self.resblocks:
            x = block(x, mask)
        return x
