"""把 OpenCLIP 的原始 FP32 NPZ 严格加载到 Jittor 双编码器。"""

from collections import Counter

import jittor as jt
import numpy as np

from verification.weights import fingerprint


def _source_name(target):
    if target == "logit_scale":
        return target
    if target.startswith("image_encoder."):
        return "visual." + target.removeprefix("image_encoder.")
    if target.startswith("text_encoder."):
        return target.removeprefix("text_encoder.")
    raise ValueError(f"无法映射模型参数：{target}")


def _require_unique(names, label):
    duplicates = sorted(k for k, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"{label}重复：{duplicates}")


def load_weights(model, weights, *, expected_sha256=None):
    """先验证所有源参数，再写入并逐项回读。返回可直接写为 JSON 的加载清单。

    expected_sha256 是 A 对原始参数内容计算的摘要，与 NPZ 文件本身的散列不同。
    """
    archive = np.load(weights, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("权重应为 NPZ 文件")
    with archive:
        _require_unique(archive.files, "NPZ 键")
        # 保留原始 dtype、形状和值，摘要、验证和写入都使用同一份数据。
        state = {key: archive[key] for key in archive.files}
    digest = fingerprint(state)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"源权重摘要与基线不一致，实际为 {digest}")

    params = model.state_dict()
    mapping = {target: _source_name(target) for target in params}
    _require_unique(mapping.values(), "源参数映射")
    expected = set(mapping.values())
    missing = sorted(expected - state.keys())
    extra = sorted(state.keys() - expected)
    if missing or extra:
        raise ValueError(f"权重键不匹配：缺失 {missing}，多余 {extra}")

    entries, prepared = [], {}
    for target, source in mapping.items():
        param, value = params[target], state[source]
        shape = tuple(param.shape)
        if value.dtype != np.float32 or str(param.dtype) != "float32":
            raise ValueError(f"{source} 应使用 FP32，源为 {value.dtype}，目标为 {param.dtype}")
        if value.shape != shape and not (
            source == "logit_scale" and value.shape == () and shape == (1,)
        ):
            raise ValueError(f"{source} 形状不匹配：{value.shape} → {shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{source} 包含 NaN 或 Inf")
        prepared[target] = value.reshape(shape)
        entries.append({
            "source": source, "target": target, "dtype": str(value.dtype),
            "source_shape": list(value.shape), "target_shape": list(shape),
        })

    for target, value in prepared.items():
        params[target].assign(jt.array(value))

    # 在所有写入完成后检查最终模型，避免后续写入覆盖之前的值。
    loaded = model.state_dict()
    if loaded.keys() != prepared.keys():
        raise ValueError("权重回读时模型键发生变化")
    for target, value in prepared.items():
        actual = loaded[target].numpy()
        if actual.dtype != value.dtype or not np.array_equal(actual, value):
            raise ValueError(f"权重回读不一致：{target}")
    return {
        "weights_sha256": digest, "total": len(entries),
        "readback_matches": len(entries), "parameters": entries,
    }
