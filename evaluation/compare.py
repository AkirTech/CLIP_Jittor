"""比较两个完整评估目录。先确认实验条件，再对照特征、logits 与准确率。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import topk


def errors(a, b):
    if a.shape != b.shape or not a.size:
        raise ValueError(f"无法比较形状 {a.shape} 和 {b.shape}")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if not np.isfinite(delta).all():
        raise ValueError("输出包含 NaN 或 Inf")
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def compare(reference, candidate):
    with np.load(reference / "golden.npz") as a, np.load(candidate / "golden.npz") as b:
        for key in ("images", "token_ids"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"固定输入不一致：{key}")
        golden = {key: errors(a[key], b[key]) for key in ("image_features", "text_features")}
        n = len(a["images"])
        c = len(a["token_ids"])
        if a["image_features"].shape[0] != n or a["text_features"].shape[0] != c:
            raise ValueError("固定输入与对应特征的数量不一致")

    with np.load(reference / "predictions.npz") as a, np.load(candidate / "predictions.npz") as b:
        for key in ("sample_ids", "labels", "prompts", "weights_sha256"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"实验条件不一致：{key}")
        x, y = a["logits"], b["logits"]
        discrepancy = errors(x, y)
        ref, test = topk(x, a["labels"]), topk(y, b["labels"])
        if x.shape != (len(a["sample_ids"]), len(a["prompts"])):
            raise ValueError("样本或提示词数量与 logits 不匹配")
        if n > len(x) or c != x.shape[1]:
            raise ValueError("固定输入与预测结果的数量不匹配")
        golden["logits"] = errors(x[:n], y[:n])
        return {
            "samples": len(x),
            "golden": golden,
            "logits": discrepancy,
            "reference_pct": ref,
            "candidate_pct": test,
            "delta_pp": {k: test[k] - ref[k] for k in ref},
            "top1_agreement_pct": float(100 * (x.argmax(1) == y.argmax(1)).mean()),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
