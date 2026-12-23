"""E：Jittor 端的独立零样本评估入口。

从 CIFAR-100 原图和类别名重新生成输入与预测，不读取基线导出的图像张量、Token ID、
特征或预测；固定样本只用于 D 的一致性验证，不参与正式分类。

使用 --short-text 自动裁去公共尾部补零，或用 --short-text 10 指定计算长度。
不传开关时保留 77 位。两种模式均保存完整 Token ID，便于校验一致性。
"""

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from evaluation.data import build_prompts, load_cifar100_test
from evaluation.report import save_run
from verification.weights import fingerprint

CONFIG = Path(__file__).resolve().parents[1] / "configs/vit_b32_cifar100.json"
CONTEXT_LENGTH = 77


def parse_short_text(value):
    if value == "auto":
        return value
    if not value.isdecimal() or not 2 <= int(value) <= CONTEXT_LENGTH:
        raise ValueError(f"文本长度应为 auto 或 2 到 {CONTEXT_LENGTH} 之间的整数")
    return int(value)


def add_short_text_argument(parser):
    parser.add_argument("--short-text", nargs="?", const="auto", type=parse_short_text,
                        metavar="N", help="只裁公共尾部补零。省略 N 时自动选长，默认关闭（77 位）")


def prompt_length(token_ids, short_text):
    """在 NumPy 输入上解析本批长度，供评估记录和演示界面使用。"""
    if short_text is None:
        return CONTEXT_LENGTH
    used = int(np.nonzero(token_ids)[1].max(initial=-1)) + 1
    if used < 2:
        raise ValueError("提示词缺少有效的起止标记")
    if short_text == "auto":
        return used
    if short_text < used:
        raise ValueError(f"指定长度 {short_text} 不足，本批提示词至少需要 {used} 个位置")
    return short_text


class _LazyArchive(Mapping):
    """NpzFile 的只读惰性映射：每次只解压一个张量。

    fingerprint() 只需要按键取数组，直接把 NpzFile 包成映射即可复用同一套摘要算法，
    又不用像 dict(np.load(...)) 那样把 605 MB 的 weights.npz 整包读进内存。
    """

    def __init__(self, archive):
        self._archive = archive

    def __iter__(self):
        return iter(self._archive.files)

    def __len__(self):
        return len(self._archive.files)

    def __getitem__(self, name):
        return self._archive[name]


def _to_numpy(value):
    """jt.Var 先取 .numpy()，NumPy 数组和 Python 序列原样转 ndarray。"""
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def load_tokenizer():
    """C 交付 `jittor_clip/tokenizer.py` 后可用；返回值应为 [C, 77] 的整数矩阵。"""
    try:
        from .tokenizer import tokenize
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "缺少 jittor_clip/tokenizer.py（C 待交付），无法把提示词转成 Token ID"
        ) from exc
    return tokenize


def load_model(config, weights):
    """D 交付 `create_model` 后可用；此处只传模型名和权重路径，不做权重映射。"""
    try:
        from .model import create_model
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "缺少 jittor_clip.model.create_model（D 待交付），无法装配模型"
        ) from exc
    return create_model(model_name=config["model"], weights=weights)


def source_digest(weights, source_npz):
    """与 A、D 共用 verification.weights.fingerprint，摘要基于转换前的源参数。"""
    path = Path(source_npz) if source_npz else None
    if path is None and Path(weights).suffix == ".npz":
        path = Path(weights)
    if path is None:
        raise ValueError("无法计算源参数摘要：请用 --source-npz 指定 A 导出的 weights.npz")
    if not path.is_file():
        raise FileNotFoundError(f"找不到源参数文件：{path}")
    with np.load(path, allow_pickle=False) as archive:
        return fingerprint(_LazyArchive(archive))


def raw_logit_scale(model):
    """golden.npz 里存未取指数的 logit_scale，Jittor 张量需要先转 NumPy。"""
    value = _to_numpy(model.logit_scale)
    if value.size != 1:
        raise ValueError("logit_scale 应为标量")
    return float(value.reshape(()))


def evaluate(model, dataset, config, args, digest):
    """按原序逐批推理，写出一次实验的产物并返回 metrics 字典。"""
    import jittor as jt

    count = len(dataset) if args.limit is None else args.limit
    if not 0 < count <= len(dataset):
        raise ValueError(f"--limit 应在 1 到 {len(dataset)} 之间")
    if not 0 < config["golden_size"] <= config["batch_size"]:
        raise ValueError("golden_size 必须为正数且不超过 batch_size")

    prompts = build_prompts(dataset.classes, config["prompt"])
    raw_tokens = _to_numpy(load_tokenizer()(prompts, context_length=CONTEXT_LENGTH))
    if not np.issubdtype(raw_tokens.dtype, np.integer):
        raise ValueError(f"分词结果应为整数类型，实际为 {raw_tokens.dtype}")
    token_ids = raw_tokens.astype(np.int32)
    if token_ids.shape != (len(prompts), CONTEXT_LENGTH):
        raise ValueError(
            f"分词结果形状应为 ({len(prompts)}, {CONTEXT_LENGTH})，实际为 {token_ids.shape}"
        )
    # 保留完整 Token ID 供跨框架对照，仅缩短模型内部计算。计时包含取回 NumPy 结果。
    short_text = getattr(args, "short_text", None)
    text_length = prompt_length(token_ids, short_text)
    start_time = time.perf_counter()
    with jt.no_grad():
        ids = jt.array(token_ids)
        text = model.encode_text(ids, short_text=None if short_text is None else text_length)
        text_features = np.asarray(_to_numpy(text), dtype=np.float32)
    text_encode_ms = (time.perf_counter() - start_time) * 1000

    scores, labels = [], []
    golden_images = golden_features = None
    for start in range(0, count, config["batch_size"]):
        images = dataset.images(start, min(start + config["batch_size"], count))
        features = np.asarray(
            _to_numpy(model.encode_image(jt.array(images))), dtype=np.float32
        )
        logits = np.asarray(
            _to_numpy(model.compute_logits(jt.array(features), jt.array(text_features))),
            dtype=np.float32,
        )
        scores.append(logits)
        labels.append(dataset.labels[start:start + len(images)])
        if golden_images is None:
            take = min(len(images), config["golden_size"])
            golden_images, golden_features = images[:take], features[:take]

    logits = np.concatenate(scores)
    labels = np.concatenate(labels)
    summary = save_run(
        args.output, logits=logits, labels=labels, prompts=prompts,
        sample_ids=np.arange(count), weights_sha256=digest,
        images=golden_images, token_ids=token_ids,
        image_features=golden_features, text_features=text_features,
        logit_scale=raw_logit_scale(model),
        framework=f"jittor {getattr(jt, '__version__', 'unknown')}",
        runtime={"device": args.device, "tokenizer": "jittor_clip.tokenizer",
                 "short_text": short_text, "text_length": text_length,
                 "text_encode_ms": text_encode_ms,
                 "numpy": np.__version__},
        config=config,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, required=True, help="交给 create_model 的权重文件")
    parser.add_argument("--source-npz", type=Path, help="A 导出的原始参数 NPZ，用于与基线共用摘要")
    parser.add_argument("--output", type=Path, required=True, help="新的实验目录")
    parser.add_argument("--limit", type=int, help="仅评估前 N 张，默认完整测试集")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    add_short_text_argument(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录已存在，请更换 --output 以保留之前的实验")
    config = json.loads(args.config.read_text(encoding="utf-8"))

    import jittor as jt

    jt.flags.use_cuda = 1 if args.device == "cuda" else 0
    dataset = load_cifar100_test(args.data)
    model = load_model(config, args.weights)
    model.eval()
    evaluate(model, dataset, config, args, source_digest(args.weights, args.source_npz))


if __name__ == "__main__":
    main()
