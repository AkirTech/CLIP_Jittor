"""双编码器装配接口。编码器返回投影后、尚未归一化的二维张量。"""

import jittor as jt
from jittor import nn

from .image_encoder import ImageEncoder
from .text_encoder import TextEncoder
from .weights import load_weights


class CLIP(nn.Module):
    def __init__(self, image_encoder, text_encoder, logit_scale):
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        # 与 OpenCLIP state_dict 一致，保存的是对数，计算 logits 时只取一次 exp。
        self.logit_scale = logit_scale

    def encode_image(self, images):
        return jt.normalize(self.image_encoder(images), dim=1, eps=1e-12)

    def encode_text(self, token_ids):
        return jt.normalize(self.text_encoder(token_ids), dim=1, eps=1e-12)

    def compute_logits(self, image_features, text_features):
        return nn.matmul_transpose(self.logit_scale.exp() * image_features, text_features)

    def execute(self, images, token_ids):
        return self.compute_logits(self.encode_image(images), self.encode_text(token_ids))


def create_model(model_name, weights, *, expected_sha256=None):
    """从本地 NPZ 创建推理模型。可传入基线摘要，加载清单见 model.load_report。"""
    if model_name != "ViT-B-32-quickgelu":
        raise ValueError(f"不支持的模型：{model_name}")
    model = CLIP(ImageEncoder(), TextEncoder(), jt.zeros(1, dtype=jt.float32))
    model.load_report = load_weights(model, weights, expected_sha256=expected_sha256)
    model.eval()
    return model
