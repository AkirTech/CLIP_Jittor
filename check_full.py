"""CIFAR-100 全量结果核验。仅依赖 NumPy，不下载数据、不改文件、不重新推理。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# 第一项是原始 TorchScript 文件的散列。第二项来自本次运行，按参数内容计算。
ARCHIVE_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
PARAM_SHA = "083a718789dc8527f10651077d17813a35ae081deb82eedecbf7ed58fa2f788e"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(names, get_array):
    """与baseline_torch/run.py一致。每次只处理一个参数，控制内存占用。"""
    digest = hashlib.sha256()
    for name in sorted(names):
        value = get_array(name)
        digest.update(f"{name}:{value.dtype}:{value.shape}:".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def check_archive(path):
    # 只有通过文件散列校验后才交给 torch.jit.load，并通过文件对象兼容中文路径。
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == ARCHIVE_SHA,
              "原文件 SHA-256 不匹配，停止加载。")
        import torch
        stream.seek(0)
        state = torch.jit.load(stream, map_location="cpu").state_dict()
    for name in ("input_resolution", "context_length", "vocab_size"):
        state.pop(name, None)
    signature = fingerprint(state, lambda k: state[k].float().numpy())
    print("原始权重的 FP32 参数摘要", signature)
    check(signature == PARAM_SHA, "原始权重映射到 FP32 后与本次记录不符。")
    print(f"[通过] 原始权重，共 {len(state)} 个张量。")


def check_run(root):
    """检查本次特定实验的参数、样本、分类指标和 Golden Batch。"""
    paths = [root / n for n in ("metrics.json", "predictions.npz", "golden.npz", "weights.npz")]
    for path in paths:
        check(path.is_file() and path.stat().st_size > 0, f"文件缺失或为空：{path}")
    meta = json.loads(paths[0].read_text(encoding="utf-8-sig"))
    check((meta["dataset"], meta["split"], meta["samples"]) == ("CIFAR100", "test", 10000),
          "需要 CIFAR100 完整测试集。")
    check(meta["weights_sha256"] == PARAM_SHA, "metrics.json 的权重摘要与本次记录不同。")
    cfg = meta["config"]
    check(cfg["model"] == "ViT-B-32-quickgelu" and cfg["golden_size"] == 8
          and cfg["prompt"] == "a photo of a {class_name}." and cfg["batch_size"] == 32
          and meta["precision"] == "fp32", "模型、提示模板、批次设置或精度有变。")
    with np.load(paths[1], allow_pickle=False) as pred:
        scores, labels = pred["logits"], pred["labels"]
        check(scores.shape == (10000, 100) and np.isfinite(scores).all(), "分类得分形状或数值异常。")
        check(labels.shape == (10000,) and np.issubdtype(labels.dtype, np.integer)
              and np.all((labels >= 0) & (labels < 100))
              and np.all(np.bincount(labels, minlength=100) == 100), "标签数量或分布异常。")
        check(np.array_equal(pred["sample_ids"], np.arange(10000)), "样本顺序或编号不符。")
        check(len(np.unique(pred["prompts"])) == 100 and pred["prompts"].shape == (100,),
              "提示词数量或唯一性异常。")
        check(str(pred["weights_sha256"].item()) == PARAM_SHA, "预测文件的参数摘要不同。")
    # 每行是一张图，每列对应一个类别。并列时按类别索引从小到大排序。
    ranking = np.argsort(-scores, axis=1, kind="stable")
    for k, expected in [(1, 6448), (5, 8840)]:
        hits = int(np.any(ranking[:, :k] == labels[:, None], axis=1).sum())
        rate = hits / len(labels) * 100
        print(f"Top-{k}   {hits}/{len(labels)} = {rate:.2f}%")
        check(hits == expected and abs(rate - float(meta["accuracy_pct"][f"top{k}"])) < 0.0001,
              f"Top-{k} 计数不同。请检查文件是否来自同一轮实验，并核对同分处理规则。")
    with np.load(paths[2], allow_pickle=False) as batch:
        for key, shape in {"images": (8, 3, 224, 224), "token_ids": (100, 77),
                           "image_features": (8, 512), "text_features": (100, 512)}.items():
            check(batch[key].shape == shape and np.isfinite(batch[key]).all(), f"{key} 形状或数值异常。")
        v, t = batch["image_features"], batch["text_features"]
        for a in (v, t):
            check(np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5), "特征未按行归一化。")
        # 存储的是取指数前的标量。复算首 8 行共 800 个得分。
        restored = (np.exp(batch["logit_scale"].item()) * v) @ t.T
        delta = np.max(np.abs(restored - scores[:8]))
        print(f"首 8 张图片得分的最大绝对差为 {delta:.8g}")
        check(np.allclose(restored, scores[:8], atol=1e-4, rtol=1e-5),
              "首批得分超出本核验脚本的容差，请核对输入和计算精度。")
    with np.load(paths[3], allow_pickle=False) as weight:
        sha = fingerprint(weight.files, weight.__getitem__)
        print(f"weights.npz 张量数 {len(weight.files)}，参数摘要 {sha}")
        check(sha == PARAM_SHA, "权重内容与报告不符。")
    print("[通过] 四个文件与本次记录一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/full_local"))
    parser.add_argument("--archive", type=Path, help="可选的原始 ViT-B-32.pt 路径")
    parser.add_argument("--archive-only", action="store_true", help="仅核验原始文件，须同时使用 --archive")
    args = parser.parse_args()
    if args.archive_only and not args.archive:
        parser.error("--archive-only 参数需要 --archive")
    try:
        if args.archive:
            check_archive(args.archive)
        if not args.archive_only:
            check_run(args.folder)
    except (ValueError, KeyError, OSError, RuntimeError) as err:
        raise SystemExit(f"[未通过] {err}") from err
