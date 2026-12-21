"""按同名检查点比较两份中间特征；输入为无 pickle 的 NPZ。"""

import argparse
import json

import numpy as np


def errors(a, b, *, atol=None, rtol=0.0):
    """a 是参考值。指定绝对容差时另统计逐元素超限数量。"""
    if a.shape != b.shape or not a.size:
        raise ValueError(f"无法比较形状 {a.shape} 和 {b.shape}")
    reference = a.astype(np.float64)
    delta = np.abs(reference - b.astype(np.float64))
    if not np.isfinite(delta).all():
        raise ValueError("输出包含 NaN 或 Inf")
    result = {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    if atol is not None:
        if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
            raise ValueError("容差必须是有限非负数")
        exceeded = np.count_nonzero(delta > atol + rtol * np.abs(reference))
        result.update(shape=list(a.shape), atol=atol, rtol=rtol, exceeded=int(exceeded))
    return result


def compare_layers(reference, candidate, *, atol=None, rtol=0.0):
    """按参考文件的记录顺序输出；不允许漏层或靠位置猜测对应关系。"""
    with np.load(reference, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
        if len(set(a.files)) != len(a.files) or len(set(b.files)) != len(b.files):
            raise ValueError("检查点名称重复")
        missing = sorted(set(a.files) - set(b.files))
        extra = sorted(set(b.files) - set(a.files))
        if not a.files or missing or extra:
            raise ValueError(f"检查点为空或不一致：缺失 {missing}，多出 {extra}")
        report = {}
        for name in a.files:
            try:
                report[name] = errors(a[name], b[name], atol=atol, rtol=rtol)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    print(json.dumps(compare_layers(args.reference, args.candidate), indent=2))
