"""按同名检查点比较两份中间特征；输入为无 pickle 的 NPZ。"""

import argparse
import json

import numpy as np


def errors(a, b):
    if a.shape != b.shape or not a.size:
        raise ValueError(f"无法比较形状 {a.shape} 和 {b.shape}")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if not np.isfinite(delta).all():
        raise ValueError("输出包含 NaN 或 Inf")
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def compare_layers(reference, candidate):
    """按参考文件的记录顺序输出；不允许漏层或靠位置猜测对应关系。"""
    with np.load(reference, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
        missing = sorted(set(a.files) - set(b.files))
        extra = sorted(set(b.files) - set(a.files))
        if not a.files or missing or extra:
            raise ValueError(f"检查点为空或不一致：缺失 {missing}，多出 {extra}")
        report = {}
        for name in a.files:
            try:
                report[name] = errors(a[name], b[name])
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    print(json.dumps(compare_layers(args.reference, args.candidate), indent=2))
