"""两端共用层（B 主维护，C 评审）。复用结构，不共享参数实例。"""

import jittor as jt


def quick_gelu(x):
    """与 OpenAI 权重匹配的激活函数，不要直接替换成标准 GELU。"""
    return x * jt.sigmoid(1.702 * x)
