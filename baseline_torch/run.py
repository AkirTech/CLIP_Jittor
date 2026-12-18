"""用 OpenCLIP 在 CIFAR-100 test 上评估，并导出跨框架对照数据。"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import open_clip
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from evaluation.metrics import topk

CONFIG = Path(__file__).resolve().parents[1] / "configs/vit_b32_cifar100.json"


def fingerprint(state):
    """摘要基于转换前的模型参数，不依赖文件名、压缩格式或字典插入顺序。"""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(f"{name}:{value.dtype}:{value.shape}:".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(model, tokenizer, dataset, cfg, args):
    count = len(dataset) if args.limit is None else args.limit
    if not 0 < count <= len(dataset):
        raise ValueError(f"--limit 应在 1 到 {len(dataset)} 之间")
    batch_size = cfg["batch_size"]
    if not 0 < cfg["golden_size"] <= batch_size:
        raise ValueError("golden_size 必须为正数且不超过 batch_size")

    model.eval()
    # 不重新排序类别。下划线仅在生成自然语言提示时替换。
    prompts = [cfg["prompt"].format(class_name=c.replace("_", " ")) for c in dataset.classes]
    tokens = tokenizer(prompts).to(args.device)
    text = model.encode_text(tokens, normalize=True)
    scale = model.logit_scale.exp()
    loader = DataLoader(Subset(dataset, range(count)), batch_size=batch_size, shuffle=False)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    scores, labels = [], []
    for i, (images, targets) in enumerate(loader):
        visual = model.encode_image(images.to(args.device), normalize=True)
        scores.append(((scale * visual) @ text.T).cpu().numpy())
        labels.append(targets.numpy())
        if i == 0:
            n = min(count, cfg["golden_size"])
            np.savez(output / "golden.npz", images=images[:n].numpy(),
                     token_ids=tokens.cpu().numpy(), image_features=visual[:n].cpu().numpy(),
                     text_features=text.cpu().numpy(), logit_scale=model.logit_scale.cpu().numpy())

    logits, labels = np.concatenate(scores), np.concatenate(labels)
    # 先把同一份 state_dict 移到 CPU，再导出 NumPy 数组，避免 Jittor 端引入 torch。
    state = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    digest = fingerprint(state)
    if args.export_weights:
        np.savez(output / "weights.npz", **state)
    np.savez(output / "predictions.npz", logits=logits, labels=labels, prompts=prompts,
             sample_ids=np.arange(count), weights_sha256=digest)
    summary = {
        "config": cfg, "dataset": type(dataset).__name__, "samples": count,
        "split": "test" if isinstance(dataset, torchvision.datasets.CIFAR100) else "synthetic",
        "device": args.device, "precision": "fp32", "weights_sha256": digest,
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "open_clip": open_clip.__version__,
        "accuracy_pct": topk(logits, labels),
    }
    report = json.dumps(summary, indent=2)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True, help="新的实验目录")
    parser.add_argument("--limit", type=int, help="仅评估前 N 张，默认完整测试集")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--download", action="store_true", help="允许下载 CIFAR-100")
    parser.add_argument("--export-weights", action="store_true", help="额外保存原始参数 NPZ")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录已存在，请更换 --output 以保留之前的实验")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["model"], pretrained=cfg["pretrained"], precision="fp32", device=args.device,
        require_pretrained=True,
    )
    dataset = torchvision.datasets.CIFAR100(
        args.data, train=False, transform=preprocess, download=args.download,
    )
    evaluate(model, open_clip.get_tokenizer(cfg["model"]), dataset, cfg, args)


if __name__ == "__main__":
    main()
