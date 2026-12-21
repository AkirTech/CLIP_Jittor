"""用基线目录中的权重与固定输入离线重放 OpenCLIP，导出未归一化的检查点。"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import open_clip
import torch

from verification.weights import fingerprint


@torch.inference_mode()
def capture(model, images, token_ids, *, all_layers=False):
    """两端各运行一次；hook 只在本次前向期间生效。"""
    features = {}

    def record(name):
        def hook(module, inputs, output):
            features[name] = output.detach().cpu().numpy().copy()
        return hook

    model.eval()
    towers = (
        ("visual", model.visual.transformer, model.encode_image, images),
        ("text", model.transformer, model.encode_text, token_ids),
    )
    for name, transformer, encode, inputs in towers:
        blocks = transformer.resblocks
        with ExitStack() as stack:
            for index, block in enumerate(blocks):
                if all_layers or index in (0, len(blocks) - 1):
                    handle = block.register_forward_hook(record(f"{name}.block.{index:02d}"))
                    stack.callback(handle.remove)
            # proj 是矩阵参数而非子模块；直接取 encoder 返回值，不挂 hook。
            features[f"{name}.proj"] = encode(inputs, normalize=False).cpu().numpy()
    return features


def export_features(run_dir, *, all_layers=False, device="cpu", output_dir=None):
    filename = "intermediate-all.npz" if all_layers else "intermediate.npz"
    output = (run_dir if output_dir is None else output_dir) / filename
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有文件：{output}")
    info = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if not (run_dir / "weights.npz").is_file():
        raise FileNotFoundError("缺少 weights.npz，基线运行时请指定 --export-weights")
    with np.load(run_dir / "weights.npz", allow_pickle=False) as state:
        if fingerprint(state) != info["weights_sha256"]:
            raise ValueError("权重摘要与基线不一致，请检查实验目录")
        model = open_clip.create_model(info["config"]["model"], pretrained=None, device="cpu")
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files}, strict=True)

    with np.load(run_dir / "golden.npz", allow_pickle=False) as golden:
        features = capture(
            model.to(device),
            torch.from_numpy(golden["images"]).to(device),
            torch.from_numpy(golden["token_ids"]).to(device),
            all_layers=all_layers,
        )
        # 对比归一化后的副本，避免误把混入其他实验的固定输入当作参考。
        for name, key in (("visual", "image_features"), ("text", "text_features")):
            x = features[f"{name}.proj"]
            normalized = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            np.testing.assert_allclose(normalized, golden[key], atol=1e-4, rtol=1e-4,
                                       equal_nan=False, err_msg=f"重放结果不匹配：{key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez(stream, **features)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="带 --export-weights 的基线实验目录")
    parser.add_argument("--output-dir", type=Path, help="另存参考特征，默认写入基线目录")
    parser.add_argument("--all-layers", action="store_true", help="额外保留两端所有残差块输出")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(export_features(args.run_dir, all_layers=args.all_layers, device=args.device,
                          output_dir=args.output_dir))
