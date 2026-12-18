"""双编码器装配接口。编码器返回投影后、尚未归一化的二维张量。"""

import jittor as jt
from jittor import nn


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
