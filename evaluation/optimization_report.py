"""优化前后对照结果的数据整理（供 GUI 与测试复用，不依赖 Tkinter / matplotlib）。"""

from __future__ import annotations

import json
from pathlib import Path

CONTEXT_LENGTH = 77
MODES = ("fixed", "trim", "grouped")
MODE_LABELS = {
    "fixed": "原始固定 77",
    "trim": "动态裁剪",
    "grouped": "分组去 PAD",
}


def _batch_text(batches):
    if not batches:
        return "—"
    return "、".join(f"{int(count)} × {int(length)}" for count, length in batches)


def load_optimization_summary(path):
    """读取 summary.json；path 可以是目录或 JSON 文件，返回 (summary, 实际路径)。"""
    path = Path(path).expanduser()
    summary_path = path / "summary.json" if path.is_dir() else path
    if not summary_path.is_file():
        raise FileNotFoundError(f"未找到优化对照文件：{summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"summary.json 解析失败：{exc}") from exc
    if not isinstance(summary, dict):
        raise ValueError("summary.json 顶层应为对象")
    return summary, summary_path


def _require_mapping(summary, key):
    value = summary.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"summary.json 缺少字段：{key}")
    return value


def build_optimization_view(summary):
    """把 summary.json 整理成界面表格、图表和结论可直接使用的结构。"""
    text = _require_mapping(summary, "text")
    text_timing = _require_mapping(summary, "text_timing")
    pipeline_timing = _require_mapping(summary, "pipeline_timing")
    accuracy = _require_mapping(summary, "accuracy_vs_current_fixed")

    prompts = int(summary.get("prompts") or 0)
    total_positions = prompts * CONTEXT_LENGTH
    modes = []
    for key in MODES:
        if key not in text or key not in text_timing or key not in pipeline_timing:
            raise ValueError(f"summary.json 缺少模式数据：{key}")
        item = text[key]
        timing = text_timing[key]
        pipeline = pipeline_timing[key]
        acc = accuracy.get(key, {}) if isinstance(accuracy, dict) else {}
        positions = int(item.get("encoded_positions", 0))
        reduction = ((1.0 - positions / total_positions) * 100.0
                     if total_positions else 0.0)
        modes.append({
            "key": key,
            "label": MODE_LABELS[key],
            "batch_text": _batch_text(item.get("batches")),
            "positions": positions,
            "padding": int(item.get("padding", 0)),
            "position_reduction_pct": reduction,
            "text_ms": float(timing.get("median_ms", 0.0)),
            "text_speedup": float(timing.get("speedup_vs_fixed", 1.0)),
            "text_saved_pct": float(timing.get("time_saved_pct", 0.0)),
            "pipeline_s": float(pipeline.get("median_ms", 0.0)) / 1000.0,
            "pipeline_speedup": float(pipeline.get("speedup_vs_fixed", 1.0)),
            "pipeline_saved_pct": float(pipeline.get("time_saved_pct", 0.0)),
            "top1_pct": float(acc.get("top1_pct", 0.0)),
            "top5_pct": float(acc.get("top5_pct", 0.0)),
            "top1_changed": int(acc.get("top1_changed", 0)),
            "top5_set_changed": int(acc.get("top5_set_changed", 0)),
            "max_abs_logits_error": float(acc.get("max_abs_logits_error", 0.0)),
            "max_abs_text_error": float(item.get("max_abs_text_error", 0.0)),
        })

    by_key = {mode["key"]: mode for mode in modes}
    best = max(modes, key=lambda mode: mode["text_speedup"])
    all_same = all(mode["top1_changed"] == 0 and mode["top5_set_changed"] == 0
                   for mode in modes)
    env = {
        "samples": int(summary.get("samples", 0)),
        "prompts": prompts,
        "device": str(summary.get("device", "—")),
        "precision": str(summary.get("precision", "—")),
        "threads": summary.get("torch_threads", "—"),
        "python": str(summary.get("python", "—")),
        "torch": str(summary.get("torch", "—")),
        "open_clip": str(summary.get("open_clip", "—")),
        "cpu": str(summary.get("cpu", "—")),
        "text_scope": str(summary.get("text_scope", "—")),
        "pipeline_scope": str(summary.get("pipeline_scope", "—")),
        "warmup": summary.get("warmup", "—"),
        "repeats": summary.get("repeats", "—"),
        "pipeline_repeats": summary.get("end_to_end_repeats", "—"),
    }

    def values(getter):
        return [getter(mode) for mode in modes]

    rows = [
        ("编码批次", values(lambda m: m["batch_text"])),
        ("实际编码位置数", values(lambda m: f"{m['positions']:,}")),
        ("参与编码的 PAD 数", values(lambda m: f"{m['padding']:,}")),
        ("编码位置减少", values(lambda m: "—" if m["key"] == "fixed"
                                else f"{m['position_reduction_pct']:.2f}%")),
        ("文本编码耗时中位数", values(lambda m: f"{m['text_ms']:,.2f} ms")),
        ("文本编码加速比", values(lambda m: f"{m['text_speedup']:.2f}×")),
        ("10,000 张端到端中位数", values(lambda m: f"{m['pipeline_s']:.2f} s")),
        ("端到端加速比 / 耗时减少", values(
            lambda m: f"{m['pipeline_speedup']:.3f}× / "
                      + ("—" if m["key"] == "fixed" else f"{m['pipeline_saved_pct']:.2f}%"))),
        ("Top-1 / Top-5 准确率", values(
            lambda m: f"{m['top1_pct']:.2f}% / {m['top5_pct']:.2f}%")),
        ("Top-1 / Top-5 变化图片数", values(
            lambda m: f"{m['top1_changed']} / {m['top5_set_changed']}")),
        ("分类得分最大绝对误差", values(
            lambda m: "0" if m["key"] == "fixed" else f"{m['max_abs_logits_error']:.2e}")),
    ]

    headline = (
        f"文本编码最高 {best['text_speedup']:.2f}×，"
        f"10,000 张端到端仅快 {best['pipeline_saved_pct']:.2f}%，"
        + ("分类结果完全一致" if all_same else "分类结果存在变化")
    )
    return {
        "modes": modes,
        "by_key": by_key,
        "best": best,
        "env": env,
        "rows": rows,
        "headline": headline,
        "all_same": all_same,
        "total_positions": total_positions,
    }