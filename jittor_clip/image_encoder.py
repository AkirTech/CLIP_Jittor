"""视觉端（B）：ViT 图像编码器，输出投影后的 [B, 512]，不做 L2 归一化。"""

import jittor as jt
from jittor import nn

from .transformer import Transformer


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


class ImageEncoder(nn.Module):
    """ViT 图像编码器（默认 ViT-B/32 QuickGELU），输出未归一化的投影 [B, output_dim]。

    输入为 FP32 `[B, 3, input_resolution, input_resolution]`；49 个图块加 1 个
    CLS 共 50 个 token，视觉注意力不加因果掩码，取 CLS 位置投影后返回。
    参数名与 OpenCLIP 视觉塔一致（conv1、class_embedding、positional_embedding、
    ln_pre、transformer.resblocks.*、ln_post、proj），便于 D 按原键加载权重。
    """

    def __init__(self, input_resolution: int = 224, patch_size: int = 32,
                 width: int = 768, layers: int = 12, heads: int = 12,
                 output_dim: int = 512):
        super().__init__()
        if input_resolution <= 0 or patch_size <= 0:
            raise ValueError("input_resolution 与 patch_size 必须为正数")
        if input_resolution % patch_size != 0:
            raise ValueError("input_resolution 必须能被 patch_size 整除")
        if output_dim <= 0:
            raise ValueError("output_dim 必须为正数")
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.width = width
        self.layers = layers
        self.heads = heads
        self.output_dim = output_dim

        grid = input_resolution // patch_size
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = jt.randn(width) * scale
        self.positional_embedding = jt.randn(grid * grid + 1, width) * scale
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = jt.randn(width, output_dim) * scale

    def execute(self, images):
        if images.ndim != 4:
            raise ValueError("图像输入应为 [B, 3, H, W]")
        _, channels, height, width = images.shape
        if channels != 3:
            raise ValueError("图像输入通道数应为 3")
        if height != self.input_resolution or width != self.input_resolution:
            raise ValueError(f"图像分辨率应为 {self.input_resolution}x{self.input_resolution}")
        patches = self.conv1(images)  # [B, width, grid, grid]
        tokens = build_image_tokens(patches, self.class_embedding, self.positional_embedding)
        tokens = self.ln_pre(tokens)
        tokens = self.transformer(tokens)  # [B, 1 + grid^2, width]，无因果掩码
        cls = self.ln_post(tokens[:, 0, :])  # [B, width]
        return jt.matmul(cls, self.proj)  # [B, output_dim]，不归一化
