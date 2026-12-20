"""E：把一次独立评估落盘成 golden.npz / predictions.npz / metrics.json。

文件内容按 docs/workflow.md 的「文件约定」组织：golden.npz 只放固定样本和两端特征，
predictions.npz 放全量预测，metrics.json 记录运行条件与准确率。输出目录必须不存在，
保证同一目录不会被两批实验覆盖。
"""

import json
import platform
from pathlib import Path

import numpy as np

from .metrics import topk

# 与 check_full.py 的 golden 检查保持一致：特征行 L2 范数允许的偏差。
NORM_ATOL = 1e-5


def _check_normalized(features, name):
    """check_full.py 要求 golden 中的图文特征按行 L2 归一化，偏差不超过 1e-5。"""
    if not np.isfinite(features).all():
        raise ValueError(f"{name} 含 NaN 或 Inf")
    norms = np.linalg.norm(features, axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_ATOL):
        raise ValueError(
            f"{name} 未按行 L2 归一化：范数范围 {norms.min():.6g} ~ {norms.max():.6g}"
        )


def save_run(output, *, logits, labels, prompts, sample_ids, weights_sha256,
             images, token_ids, image_features, text_features, logit_scale,
             framework, runtime=None, config=None):
    """写一次实验的全部产物，返回写入 metrics.json 的字典。"""
    output = Path(output)
    logits = np.asarray(logits, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    prompts = [str(prompt) for prompt in prompts]
    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    images = np.asarray(images, dtype=np.float32)
    token_ids = np.asarray(token_ids, dtype=np.int32)
    image_features = np.asarray(image_features, dtype=np.float32)
    text_features = np.asarray(text_features, dtype=np.float32)

    if logits.ndim != 2:
        raise ValueError("logits 应为 [N, C] 的二维数组")
    if logits.shape[1] != len(prompts):
        raise ValueError("logits 的列数必须等于提示词数量")
    if not np.isfinite(logits).all():
        raise ValueError("logits 含 NaN 或 Inf")
    if labels.shape != (logits.shape[0],) or sample_ids.shape != (logits.shape[0],):
        raise ValueError("logits、labels、sample_ids 的样本数必须一致")
    if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
        raise ValueError("固定样本图像应为 [G, 3, 224, 224]")
    if token_ids.ndim != 2:
        raise ValueError("token_ids 应为 [C, context_length] 的二维矩阵")
    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("图文特征应为 [batch, 512] 的二维数组")
    if images.shape[0] != image_features.shape[0]:
        raise ValueError("固定样本图像与图像特征数量不一致")
    if token_ids.shape[0] != len(prompts) or text_features.shape[0] != len(prompts):
        raise ValueError("提示词、Token ID 与文本特征数量不一致")
    _check_normalized(image_features, "image_features")
    _check_normalized(text_features, "text_features")
    if np.asarray(logit_scale).size != 1:
        raise ValueError("logit_scale 应为标量")
    if output.exists():
        raise FileExistsError(f"{output} 已存在，请更换 --output 以保留之前的实验")
    try:
        # exist_ok=False 兜住“检查之后、创建之前被别人抢先建目录”的竞争情况。
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"{output} 已存在，请更换 --output 以保留之前的实验") from exc

    np.savez(output / "golden.npz", images=images, token_ids=token_ids,
             image_features=image_features, text_features=text_features,
             logit_scale=np.float64(logit_scale))
    np.savez(output / "predictions.npz", sample_ids=sample_ids, labels=labels,
             prompts=np.array(prompts), weights_sha256=weights_sha256, logits=logits)

    # 字段与 A 的 metrics.json 保持同名：framework/runtime 记录框架差异，
    # dataset/split/device/precision/config/samples/weights_sha256/accuracy_pct 两边一致。
    summary = {
        "framework": framework,
        "runtime": {"python": platform.python_version(), **(runtime or {})},
        "dataset": "CIFAR100",
        "split": "test",
        "device": (runtime or {}).get("device", "cpu"),
        "config": config,
        "samples": int(logits.shape[0]),
        "classes": len(prompts),
        "precision": "fp32",
        "weights_sha256": weights_sha256,
        "accuracy_pct": topk(logits, labels),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    return summary