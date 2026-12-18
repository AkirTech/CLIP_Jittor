"""按固定样本顺序、类别顺序进行零样本评估。"""

import numpy as np


def topk(logits, labels):
    """返回百分制准确率；同分时以较小的类别 ID 优先。"""
    if logits.ndim != 2 or not len(logits) or logits.shape[1] < 5:
        raise ValueError("logits 必须为非空 [N, C]，且 C >= 5")
    if not np.isfinite(logits).all():
        raise ValueError("logits 含 NaN 或 Inf")
    if labels.shape != (len(logits),) or labels.dtype.kind not in "iu":
        raise ValueError("labels 必须为 [N] 整数数组")
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("类别 ID 越界")
    ranking = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    hits = ranking == labels[:, None]
    return {f"top{k}": float(hits[:, :k].any(axis=1).mean() * 100) for k in (1, 5)}
