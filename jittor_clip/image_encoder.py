"""视觉端（B）：在这里实现 ImageEncoder，返回投影后的 [B, 512]，不做 L2 归一化。"""

import jittor as jt


def build_image_tokens(patches, class_embedding, positional_embedding):
    """将卷积结果 [B, D, H, W] 按行展开，前置 CLS，再加入位置编码。"""
    batch, width, height, grid_width = patches.shape
    length = height * grid_width
    if tuple(class_embedding.shape) != (width,):
        raise ValueError("CLS 向量维度与卷积通道不一致")
    if tuple(positional_embedding.shape) != (length + 1, width):
        raise ValueError("视觉位置编码应覆盖 CLS 和全部图块")
    tokens = patches.reshape(batch, width, length).transpose(0, 2, 1)
    cls = class_embedding.reshape(1, 1, width).broadcast([batch, 1, width])
    return jt.concat([cls, tokens], dim=1) + positional_embedding
