"""固定输入、归一化图文特征及对应 logits 的一致性检查。"""

import numpy as np

from .compare_layers import errors


def compare_golden(reference, candidate, ref_logits, test_logits, *,
                   atol=None, rtol=0.0, logits_atol=None):
    """两个目录各自生成 golden.npz；logits 来自各自预测文件的前 G 行。"""
    with np.load(reference / "golden.npz", allow_pickle=False) as a, \
            np.load(candidate / "golden.npz", allow_pickle=False) as b:
        for key in ("images", "token_ids"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"固定输入不一致：{key}")
        n, c = len(a["images"]), len(a["token_ids"])
        if a["image_features"].shape[0] != n or a["text_features"].shape[0] != c:
            raise ValueError("固定输入与对应特征的数量不一致")
        for logits in (ref_logits, test_logits):
            if logits.ndim != 2 or n > len(logits) or c != logits.shape[1]:
                raise ValueError("固定输入与预测结果的数量不匹配")
        report = {key: errors(a[key], b[key], atol=atol, rtol=rtol)
                  for key in ("image_features", "text_features")}
        report["logits"] = errors(ref_logits[:n], test_logits[:n], rtol=rtol,
                                  atol=atol if logits_atol is None else logits_atol)
        return report
