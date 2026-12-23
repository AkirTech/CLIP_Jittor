"""用OpenCLIP在CIFAR-100 test上评估，并导出跨框架对照数据。"""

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



# 仅针对本项目的 OpenAI CLIP ViT-B/32（QuickGELU、右侧补 0、EOT=49407）。
# 分词器和权重文件保持不变，以下操作只影响本次推理。
def text_batches(ids, mode):
    """在 CPU 上确定有效长度。返回原类别行号和本批实际送入模型的 Token。"""
    if ids.ndim != 2 or not ids.size or ids.dtype.kind not in "iu":
        raise ValueError("token_ids 必须是非空二维整数数组")
    end = ids == 49407
    if not np.all(end.sum(axis=1) == 1):
        raise ValueError("每条文本必须恰好有一个 EOT=49407")
    lengths = end.argmax(axis=1) + 1  # 包含 EOT，不能直接数非零值
    if np.any(ids[np.arange(ids.shape[1])[None, :] >= lengths[:, None]] != 0):
        raise ValueError("检测到 EOT 后有非零 Token，请核对分词器")
    if mode == "trim":
        # 只去掉所有文本共同的尾部填充，仍编码一个批次。
        return [(np.arange(len(ids)), np.ascontiguousarray(ids[:, :int(lengths.max())]))]
    if mode != "grouped":
        raise ValueError("裁剪模式应为 trim 或 grouped")
    # 每一组长度相同，最后一列恰好是EOT。
    batches = []
    for length in np.unique(lengths):
        rows = np.flatnonzero(lengths == length)
        batches.append((rows, np.ascontiguousarray(ids[rows, :int(length)])))
    return batches


def encode_short(model, tokens):
    """OpenCLIP 3.2.0 标准 CLIP 文本塔，输入布局为 [批量, 长度]。"""
    length = tokens.shape[1]
    # 第 1 处：只取实际长度对应的位置向量，不修改原始 77 行参数。
    x = model.token_embedding(tokens)
    x = x + model.positional_embedding[:length].to(dtype=x.dtype)
    # 第 2 处：沿两个序列维度同时裁剪，保留原模型的因果约束。
    mask = model.attn_mask[:length, :length].contiguous()
    x = model.transformer(x, attn_mask=mask)
    x = model.ln_final(x)
    # 第 3 处：各条文本实际长度可能不同，取各自 EOT 的特征。
    eot = (tokens == 49407).long().argmax(dim=1)
    x = x[torch.arange(tokens.shape[0], device=tokens.device), eot]
    proj = model.text_projection
    x = proj(x) if isinstance(proj, torch.nn.Linear) else x @ proj
    return torch.nn.functional.normalize(x, dim=-1)


def encode_prompts(model, tokens_cpu, args):
    """保留原始分词结果用于 golden.npz，仅缩短文本塔内部的计算长度。"""
    mode = args.text_mode
    if mode == "fixed":
        return model.encode_text(tokens_cpu.to(args.device), normalize=True), {
            "mode": mode, "batches": [list(tokens_cpu.shape)]}
    if getattr(model, "attn_mask", None) is None or model.attn_mask.ndim != 2:
        raise ValueError("优化分支需要标准 CLIP 二维因果注意力掩码")
    batches = text_batches(tokens_cpu.numpy(), mode)
    info = {"mode": mode, "batches": [list(a.shape) for _, a in batches],
            "input_positions": int(tokens_cpu.numel()),
            "encoded_positions": int(sum(a.size for _, a in batches))}
    features = [encode_short(model, torch.from_numpy(a).to(args.device)) for _, a in batches]
    if len(features) == 1:
        text = features[0]
    else:
        # 同长度的类别在原列表中并不相邻。恢复顺序，避免类别和标签错位。
        order = np.concatenate([rows for rows, _ in batches])
        inverse = torch.as_tensor(np.argsort(order), dtype=torch.long, device=args.device)
        text = torch.cat(features, dim=0).index_select(0, inverse)
    if args.verify_text:
        # 仅对照时额外执行一次固定长度编码。测速度时请关闭此选项。
        reference = model.encode_text(tokens_cpu.to(args.device), normalize=True)
        info["max_abs_text_error"] = (text - reference).abs().max().item()
        print("文本特征最大绝对误差", info["max_abs_text_error"])
        # 这是本实验选用的 FP32 绝对容差，可根据小组验收标准调整。
        torch.testing.assert_close(text, reference, atol=1e-5, rtol=0)
    return text, info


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
    # 原文件第 42、43 行。先在 CPU 分词，再选择实际送入编码器的长度。
    tokens = tokenizer(prompts).cpu()
    text, text_info = encode_prompts(model, tokens, args)
    print("文本编码模式和实际批次", text_info)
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
        "text_encoding": text_info,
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
    parser.add_argument("--text-mode", choices=["fixed", "trim", "grouped"], default="fixed",
                        help="fixed 原版，trim 按批次最长文本裁剪，grouped 按等长分组")
    parser.add_argument("--verify-text", action="store_true", help="与原始文本编码器比较所有类别特征")
    args = parser.parse_args()
    if args.verify_text and args.text_mode == "fixed":
        parser.error("--verify-text 需要配合 --text-mode trim 或 grouped")
    if args.output.exists():
        parser.error("输出目录已存在，请更换 --output 以保留之前的实验")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.text_mode != "fixed" and cfg["model"] != "ViT-B-32-quickgelu":
        parser.error("优化分支只适用于本项目的 ViT-B-32-quickgelu")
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
