"""D 的固定样本回归。只用于跨框架验证，不作为独立分类入口。"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import jittor as jt
import numpy as np

from verification.compare_layers import compare_layers
from verification.golden import compare_golden

from .model import create_model
from .tokenizer import tokenize


def capture(model, images, token_ids, *, all_layers=False):
    """一次前向采集残差块、归一化前的投影、归一化特征及 logits。"""
    layers = {}

    def attach(module, name):
        def hook(module, inputs, output, *args):
            layers[name] = output.numpy().copy()

        # Jittor 1.3.11 每个模块仅保留一个前向钩子，不能覆盖调用方的钩子。
        if hasattr(module, "__fhook__"):
            raise ValueError(f"{name} 已有前向钩子")
        module.register_forward_hook(hook)
        stack.callback(module.remove_forward_hook)

    model.eval()
    with jt.no_grad(), ExitStack() as stack:
        for name, encoder in (("visual", model.image_encoder), ("text", model.text_encoder)):
            blocks = encoder.transformer.resblocks
            for index, block in enumerate(blocks):
                if all_layers or index in (0, len(blocks) - 1):
                    attach(block, f"{name}.block.{index:02d}")
            attach(encoder, f"{name}.proj")
        visual = model.encode_image(jt.array(images))
        text = model.encode_text(jt.array(token_ids))
        logits = model.compute_logits(visual, text).numpy().copy()
        golden = {
            "images": images, "token_ids": token_ids,
            "image_features": visual.numpy().copy(), "text_features": text.numpy().copy(),
            "logit_scale": model.logit_scale.numpy().reshape(()).copy(),
        }
    return layers, golden, logits


def _inputs(baseline, info, bpe_path):
    """独立分词并逐项核对，只把图片张量作为固定的视觉输入。"""
    with np.load(baseline / "predictions.npz", allow_pickle=False) as pred:
        if pred["weights_sha256"].item() != info["weights_sha256"]:
            raise ValueError("预测与基线元数据的权重摘要不一致")
        prompts = pred["prompts"]
        n = min(info["samples"], info["config"]["golden_size"])
        sample_ids = pred["sample_ids"][:n]
        if n <= 0 or not np.array_equal(sample_ids, np.arange(n)):
            raise ValueError("固定样本编号或数量错误")
        scores = pred["logits"]
        if scores.shape != (info["samples"], len(prompts)):
            raise ValueError("基线 logits 与样本、提示词数量不匹配")
        ref_logits = scores[:n].copy()
    ids = tokenize(prompts.tolist(), bpe_path=bpe_path)
    with np.load(baseline / "golden.npz", allow_pickle=False) as data:
        images = data["images"]
        if (images.shape != (n, 3, 224, 224) or images.dtype != np.float32
                or not np.isfinite(images).all()):
            raise ValueError("固定图像应为有限 FP32 张量 [G,3,224,224]")
        if not np.array_equal(ids, data["token_ids"]):
            raise ValueError("独立分词的 token_ids 与基线不一致")
        return images, ids, data["logit_scale"], ref_logits, sample_ids


def verify(baseline, output, *, reference_dir=None, all_layers=False, bpe_path=None):
    """在新目录中写出验证产物和报告，超限时保留报告并抛出异常。"""
    baseline, output = Path(baseline), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有目录：{output}")
    name = "intermediate-all.npz" if all_layers else "intermediate.npz"
    reference = (baseline if reference_dir is None else Path(reference_dir)) / name
    if not reference.is_file():
        raise FileNotFoundError(f"缺少 PyTorch 参考特征：{reference}")
    info = json.loads((baseline / "metrics.json").read_text(encoding="utf-8-sig"))
    if info["precision"] != "fp32":
        raise ValueError("仅支持 FP32 基线")
    images, ids, scale, ref_logits, sample_ids = _inputs(baseline, info, bpe_path)
    model = create_model(info["config"]["model"], baseline / "weights.npz",
                         expected_sha256=info["weights_sha256"])
    if not np.array_equal(scale, model.logit_scale.numpy().reshape(())):
        raise ValueError("固定样本的 logit_scale 与权重不一致")
    layers, golden, logits = capture(model, images, ids, all_layers=all_layers)

    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / name, **layers)
    np.savez(output / "golden.npz", **golden)
    np.save(output / "logits.npy", logits, allow_pickle=False)
    (output / "parameters.json").write_text(
        json.dumps(model.load_report, indent=2) + "\n", encoding="utf-8")

    # 沿用固定输入重放的 FP32 容差。logits 经 exp(logit_scale) 放大，单设绝对容差。
    checks = compare_layers(reference, output / name, atol=1e-4, rtol=1e-4)
    checks.update(compare_golden(baseline, output, ref_logits, logits,
                                 atol=1e-4, rtol=1e-4, logits_atol=1e-3))
    failed = [key for key, values in checks.items() if values["exceeded"]]
    disagreements = sample_ids[ref_logits.argmax(1) != logits.argmax(1)].tolist()
    report = {
        "model": info["config"]["model"], "weights_sha256": model.load_report["weights_sha256"],
        "sample_ids": sample_ids.tolist(), "token_ids_matched": int(ids.size),
        "top1_disagreements": disagreements, "checks": checks,
        "passed": not failed and not disagreements,
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise ValueError(f"超限项 {failed}，Top-1 分歧样本 {disagreements}，详见 {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="A 的基线目录，含原始 weights.npz")
    parser.add_argument("--reference-dir", type=Path, help="PyTorch 参考特征目录，默认使用基线目录")
    parser.add_argument("--output", required=True, type=Path, help="新的固定输入验证目录")
    parser.add_argument("--bpe-path", type=Path, help="原版 BPE 词表，也可设置 CLIP_BPE_PATH")
    parser.add_argument("--all-layers", action="store_true", help="采集并对照全部残差块")
    args = parser.parse_args()
    print(verify(**vars(args)))
