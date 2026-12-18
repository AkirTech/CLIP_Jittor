"""比较两个完整评估目录。先确认实验条件，再对照特征、logits 与准确率。"""

import argparse
import json
from pathlib import Path

import numpy as np

from verification.golden import compare_golden
from verification.compare_layers import errors

from .metrics import topk


def compare(reference, candidate):
    # 固定样本由 D 的验证模块检查；这里仅汇总，保持已有输出字段。
    with np.load(reference / "predictions.npz") as a, np.load(candidate / "predictions.npz") as b:
        for key in ("sample_ids", "labels", "prompts", "weights_sha256"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"实验条件不一致：{key}")
        x, y = a["logits"], b["logits"]
        discrepancy = errors(x, y)
        ref, test = topk(x, a["labels"]), topk(y, b["labels"])
        if x.shape != (len(a["sample_ids"]), len(a["prompts"])):
            raise ValueError("样本或提示词数量与 logits 不匹配")
        golden = compare_golden(reference, candidate, x, y)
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
