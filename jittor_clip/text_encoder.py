"""文本端（C）：在这里实现 TextEncoder，返回投影后的 [C, 512]，不做 L2 归一化。"""

import jittor as jt


def causal_mask(length):
    """加到 attention logits 上：可见位置为 0，未来位置为负无穷，不屏蔽对角线。"""
    if length < 1:
        raise ValueError("文本序列长度必须为正数")
    positions = jt.arange(length)
    future = positions.reshape(1, length) > positions.reshape(length, 1)
    # 用 where 而非乘以 -inf，避免 0 * -inf 产生 NaN。
    return jt.where(future, float("-inf"), 0.0)
