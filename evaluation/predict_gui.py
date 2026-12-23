"""E 附加工具：CLIP_Jittor 的 Tkinter 演示界面（单图推理 + 概率图 + 得分分布 + 基线对照）。

布局参考课程里另一项目的 Tkinter 模板：ttk clam 主题 + Notebook 标签页 + matplotlib 图表 +
底部状态栏。为 CLIP 补了「结果对照」页：左边基线（A 的 `runs/torch-full`）、右边复现
（E 的 `runs/jittor-full`），读两份结果目录，复用 `evaluation.compare` 输出对照表和图。
「优化对比」页读取 `summary.json`（原始固定 77 / 动态裁剪 / 分组去 PAD），展示文本编码、
10,000 张端到端耗时与分类结果的一致性对照。

启动：
    python -m evaluation.predict_gui
    python -m evaluation.predict_gui --weights runs/jittor-full/weights.npz --image 某张图.png

现在默认是占位后端 DemoPredictor（分数由图片内容哈希伪随机生成，只用于演示界面，**不是真实模型结果**）。
模型到位后（C 的 tokenizer、D 的 create_model、权重文件）在「模型设置 → 路径」填权重，
点「开始推理」即自动切到 JittorPredictor：
    PIL 图像 -> evaluation.data.preprocess_image -> create_model
    -> encode_text / encode_image / compute_logits -> softmax -> Top-5

依赖：numpy、pillow、matplotlib、tkinter（不需要 torch / open_clip）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import queue
import random
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from evaluation.compare import compare as compare_runs
from evaluation.data import build_prompts, load_cifar100_test, preprocess_image
from evaluation.optimization_report import build_optimization_view, load_optimization_summary
from jittor_clip.run import (CONTEXT_LENGTH, add_short_text_argument,
                             parse_short_text, prompt_length)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/vit_b32_cifar100.json"
MODE_COLORS = {"baseline": "#4c78a8", "candidate": "#54a24b"}
OPTIMIZATION_COLORS = {"fixed": "#94a3b8", "trim": "#3b82f6", "grouped": "#16a34a"}

# CIFAR-100 的 100 个细分类别，顺序与数据集 meta 的 fine_label_names 一致。
# 只在找不到 data/cifar-100-python/meta 时作为兜底，拿到数据后优先读 meta。
CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank",
    "telephone", "television", "tiger", "tractor", "train", "trout", "tulip",
    "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]


# ============================================================ 数据与后端（纯逻辑，无界面）

def load_class_names(data_root=None):
    """优先从 CIFAR-100 的 meta 读原始类别名；没有数据时退回内置的 100 类列表。"""
    if data_root:
        root = Path(data_root)
        folder = root / "cifar-100-python" if (root / "cifar-100-python").is_dir() else root
        meta_path = folder / "meta"
        if meta_path.is_file():
            with meta_path.open("rb") as handle:
                meta = pickle.load(handle, encoding="latin1")
            names = [n.decode("ascii") if isinstance(n, bytes) else str(n)
                     for n in meta["fine_label_names"]]
            if len(names) == 100:
                return names
    return list(CIFAR100_CLASSES)


def softmax(scores):
    """数值稳定的 softmax，返回 float64 概率。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if not np.isfinite(scores).all():
        raise ValueError("预测得分含 NaN 或 Inf")
    shifted = np.exp(scores - scores.max())
    return shifted / shifted.sum()


@dataclass
class Prediction:
    """一次预测结果：Top-5 类别编号/概率/原始得分、全部 100 类得分和耗时。"""

    class_ids: np.ndarray      # Top-5 类别编号，按得分降序
    probabilities: np.ndarray  # Top-5 在每个类别上的 softmax 概率
    logits: np.ndarray         # Top-5 原始得分
    scores: np.ndarray         # 全部类别的原始得分 [C]
    latency_ms: float
    grid: object = None        # 7×7 图像 patch 显著性网格（float32，0~1），算不出时为 None
    grid_note: str = ""        # 网格来源说明（占位/梯度）


def rank_top(scores, k=5, grid=None, grid_note=""):
    """按得分降序取前 k 类；同分时小类别 ID 优先（与 evaluation.metrics.topk 一致）。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if not np.isfinite(scores).all():
        raise ValueError("预测得分含 NaN 或 Inf")
    k = min(k, len(scores))
    order = np.argsort(-scores, kind="stable")[:k]
    probabilities = softmax(scores)
    return Prediction(order.astype(np.int64), probabilities[order], scores[order],
                      scores, 0.0, grid, grid_note)


def _smooth_grid(rng):
    """生成一张 7×7 平滑随机网格（0~1），占位热力图用，视觉上像显著性图。"""
    raw = rng.normal(0.0, 1.0, (7, 7))
    padded = np.pad(raw, 1, mode="edge")
    blurred = sum(
        padded[dy:dy + 7, dx:dx + 7] * weight
        for dy, weight_y in enumerate((0.25, 0.5, 0.25))
        for dx, weight_x in enumerate((0.25, 0.5, 0.25))
        for weight in (weight_y * weight_x,)
    )
    low, high = float(blurred.min()), float(blurred.max())
    return ((blurred - low) / (high - low + 1e-12)).astype(np.float32)


class DemoPredictor:
    """占位后端：不加载任何模型，同一张图结果稳定，但分数是假的。"""

    is_demo = True
    label = "占位演示（未接模型，分数为假）"

    def __init__(self, class_names):
        self.class_names = list(class_names)

    def predict(self, image_path):
        start = time.perf_counter()
        digest = hashlib.sha256(Path(image_path).read_bytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        # 均值 3、标准差 2，让 softmax 后的最高概率落在 0.2~0.9 这类常见范围。
        scores = rng.normal(3.0, 2.0, len(self.class_names))
        grid = _smooth_grid(rng)
        result = rank_top(scores, grid=grid, grid_note="占位（假）")
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result


class JittorPredictor:
    """真实后端：调用 C 的 tokenize、D 的 create_model 和 E 的预处理。"""

    is_demo = False
    label = "Jittor 模型"

    def __init__(self, weights_path, data_root=None, device="cpu", class_names=None,
                 short_text=None):
        import jittor as jt
        from jittor_clip.model import create_model
        from jittor_clip.tokenizer import tokenize

        self.jt = jt
        jt.flags.use_cuda = 1 if device == "cuda" else 0
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.class_names = list(class_names) if class_names else load_class_names(data_root)

        # 100 条提示词只分词、编码一次，之后每张图只算图像端。
        prompts = build_prompts(self.class_names, config["prompt"])
        tokens = tokenize(prompts, context_length=CONTEXT_LENGTH)
        if hasattr(tokens, "numpy"):
            tokens = tokens.numpy()
        tokens = np.asarray(tokens, dtype=np.int32)
        if tokens.shape != (len(prompts), CONTEXT_LENGTH):
            raise ValueError(
                f"分词结果形状应为 ({len(prompts)}, {CONTEXT_LENGTH})，实际为 {tokens.shape}"
            )
        self.tokens = tokens
        self.model = create_model(model_name=config["model"], weights=weights_path)
        self.model.eval()
        self._text_cache = {}
        self.set_text_length(short_text)

    def set_text_length(self, short_text):
        """同一权重和设备只加载一次，切换长度时复用该长度的类别特征。"""
        length = prompt_length(self.tokens, short_text)
        if length not in self._text_cache:
            with self.jt.no_grad():
                self._text_cache[length] = self.model.encode_text(
                    self.jt.array(self.tokens),
                    short_text=None if length == CONTEXT_LENGTH else length,
                )
        self.text_features = self._text_cache[length]
        self.label = f"Jittor 模型 · 文本 {length} 位"

    def _saliency_grid(self, pixels, top_id):
        """对 Top-1 类别的 logit 求输入图像梯度，取绝对值池化成 7×7 网格。

        ViT-B/32 的 patch 大小是 32，224/32=7，所以网格和 patch 一一对应。
        模型内部若用了不可导操作（如量化、硬截断）会退化，此时返回 None，
        界面显示"显著性不可用"，不影响 Top-5 结果。
        """
        try:
            jt = self.jt
            img = jt.array(pixels[None].astype(np.float32))
            features = self.model.encode_image(img)
            logits = self.model.compute_logits(features, self.text_features)
            # Jittor 的 jt.grad 第一个参数是标量损失 Var，第二个参数必须是 Var 列表。
            loss = logits[0, int(top_id)]
            grads = jt.grad(loss, [img])
            gradient = grads[0] if isinstance(grads, (list, tuple)) else grads
            grad_array = np.asarray(
                gradient.numpy() if hasattr(gradient, "numpy") else gradient,
                dtype=np.float32,
            )
            if grad_array.ndim == 4:
                grad_array = grad_array[0]
            if grad_array.shape == (3, 224, 224):
                heat = np.abs(grad_array).mean(axis=0)
            else:
                heat = np.abs(grad_array).reshape(224, 224)
            grid = heat.reshape(7, 32, 7, 32).mean(axis=(1, 3))
            low, high = float(grid.min()), float(grid.max())
            grid = (grid - low) / (high - low + 1e-12)
            return grid.astype(np.float32)
        except Exception:
            return None

    def predict(self, image_path):
        start = time.perf_counter()
        with Image.open(image_path) as image:
            pixels = preprocess_image(image)  # [3, 224, 224] float32
        features = self.model.encode_image(self.jt.array(pixels[None].astype(np.float32)))
        logits = self.model.compute_logits(features, self.text_features)
        scores = np.asarray(logits.numpy(), dtype=np.float64).ravel()
        order = np.argsort(-scores, kind="stable")
        grid = self._saliency_grid(pixels, int(order[0]))
        note = "输入梯度显著性" if grid is not None else "显著性不可用"
        result = rank_top(scores, grid=grid, grid_note=note)
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result


# ------------------------------------------------------------------ 示例图与目录辅助

def make_sample_images(folder):
    """生成 3 张合成示意图（山景 / 红果 / 蓝车），没装 CIFAR 数据时也能演示界面。

    注意：这些只是界面示例，不是 CIFAR-100 的真实图片，预测分数同样只反映当前后端。
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    samples = {}

    # 山景：渐变天空 + 太阳 + 两座山
    image = Image.new("RGB", (320, 240))
    draw = ImageDraw.Draw(image)
    for y in range(240):
        draw.line([(0, y), (320, y)], fill=(120, 170 + y // 8, 230))
    draw.ellipse([232, 30, 282, 80], fill=(255, 220, 90))
    draw.polygon([(0, 240), (110, 100), (220, 240)], fill=(70, 130, 80))
    draw.polygon([(130, 240), (230, 130), (320, 240)], fill=(50, 110, 70))
    samples["landscape"] = folder / "sample_landscape.png"
    image.save(samples["landscape"])

    # 红果：浅色背景 + 红色圆 + 绿叶
    image = Image.new("RGB", (240, 240), (245, 242, 230))
    draw = ImageDraw.Draw(image)
    draw.ellipse([55, 70, 185, 200], fill=(205, 45, 45))
    draw.ellipse([80, 92, 120, 120], fill=(235, 110, 110))
    draw.polygon([(120, 72), (150, 30), (170, 68)], fill=(45, 130, 60))
    draw.line([(120, 74), (120, 40)], fill=(90, 60, 30), width=5)
    samples["fruit"] = folder / "sample_fruit.png"
    image.save(samples["fruit"])

    # 蓝车：草地 + 马路 + 蓝色车身 + 两个轮子
    image = Image.new("RGB", (320, 220), (180, 220, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 120, 320, 220], fill=(110, 170, 90))
    draw.rectangle([0, 160, 320, 220], fill=(90, 95, 105))
    draw.rectangle([50, 100, 250, 165], fill=(45, 90, 190))
    draw.polygon([(95, 100), (125, 62), (205, 62), (225, 100)], fill=(70, 120, 215))
    draw.rectangle([108, 70, 170, 100], fill=(200, 230, 250))
    draw.ellipse([75, 150, 125, 200], fill=(30, 30, 35))
    draw.ellipse([185, 150, 235, 200], fill=(30, 30, 35))
    draw.ellipse([90, 165, 110, 185], fill=(180, 180, 185))
    draw.ellipse([200, 165, 220, 185], fill=(180, 180, 185))
    samples["vehicle"] = folder / "sample_vehicle.png"
    image.save(samples["vehicle"])

    return samples


def _resolve_path(text, base=ROOT):
    """把界面里填的相对路径按仓库根目录解析。"""
    path = Path(str(text).strip()).expanduser()
    return path if path.is_absolute() else base / path


def _read_metrics(run_dir):
    """读一次实验的 metrics.json；不存在或格式不对返回 None。"""
    path = Path(run_dir) / "metrics.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _default_optimization_dir():
    """优先使用仓库内随文档保存的优化对照目录，其次查找 runs 下的同名目录。"""
    for candidate in (
        ROOT / "docs/optimization/three_methods_cmp_full",
        ROOT / "runs/three_methods_cmp_full",
    ):
        if (candidate / "summary.json").is_file():
            return str(candidate)
    return ""


def _pick_ui_font(root):
    """优先选择能显示中文的字体；Windows / Linux 都可回退。"""
    try:
        families = set(tkfont.families(root))
    except tk.TclError:
        return "TkDefaultFont"
    for family in ("Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC",
                   "WenQuanYi Micro Hei", "SimHei", "Arial"):
        if family in families:
            return family
    return "TkDefaultFont"


# ============================================================================== 界面

class ClipApp:
    def __init__(self, root, weights_path="", device="cpu", image_path=None,
                 short_text=None, optimization_dir=None):
        self.root = root
        self.root.title("CLIP_Jittor · CIFAR-100 图像分类演示")
        self.root.geometry("1240x900")
        self.root.minsize(1000, 700)

        self.dataset = None
        try:
            self.dataset = load_cifar100_test(ROOT / "data")
        except Exception:
            self.dataset = None
        self.class_names = (list(self.dataset.classes) if self.dataset is not None
                            else load_class_names(ROOT / "data"))
        try:
            self.prompt_template = json.loads(CONFIG.read_text(encoding="utf-8"))["prompt"]
        except Exception:
            self.prompt_template = "a photo of a {class_name}."
        self.rng = random.Random()
        self.last_sample_index = None
        self.family = _pick_ui_font(root)
        self.predictor_cache = {}      # (权重路径, 设备) -> 后端对象
        self.image_path = None         # 当前选中的图片
        self.current_photo = None      # 持有 PhotoImage 引用，避免被回收
        self.last_prediction = None    # 最近一次完成的结果，切换图表类型时可重绘
        self.last_image_path = None
        self.request_id = 0            # 只接受最新一次推理请求的结果
        self.queue = queue.Queue()     # 后台线程只把结果放这里，主线程轮询更新界面
        self.diag_vars = {key: tk.StringVar(value="—") for key in (
            "top1", "top5_sum", "margin", "entropy", "perplexity", "logit_range",
            "latency", "backend")}

        self.weights_var = tk.StringVar(value=str(weights_path) if weights_path else "")
        self.device_var = tk.StringVar(value=device)
        self.short_text_var = tk.BooleanVar(value=short_text is not None)
        self.text_length_var = tk.StringVar(value=str(short_text or "auto"))
        self.optimization_dir_var = tk.StringVar(
            value=str(optimization_dir) if optimization_dir else _default_optimization_dir())
        self.optimization_view = None  # 最近一次成功加载的优化对照数据
        self.status_var = tk.StringVar(value="就绪")
        self.result_var = tk.StringVar(value="等待输入")
        self.prob_var = tk.StringVar(value="")

        self.sample_dir = Path(tempfile.mkdtemp(prefix="clip_gui_samples_"))
        self.samples = (make_sample_images(self.sample_dir)
                        if self.dataset is None else {})

        self._configure_style()
        self._build_ui()
        self._draw_empty_plots()
        self._refresh_comparison()
        self._refresh_optimization()
        self.root.after(50, self._poll_queue)
        if image_path:
            self.root.after(300, lambda: self.load_image(Path(image_path)))

    # ------------------------------------------------------------------ 样式
    def _configure_style(self):
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name).configure(family=self.family)
            except tk.TclError:
                pass
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=(self.family, 17, "bold"))
        style.configure("Subtitle.TLabel", foreground="#666")
        style.configure("Section.TLabel", font=(self.family, 11, "bold"))
        style.configure("Result.TLabel", font=(self.family, 16, "bold"), foreground="#2563eb")
        style.configure("Optimization.TLabel", font=(self.family, 12, "bold"),
                        foreground="#166534")
        style.configure("Neutral.TLabel", foreground="#777", font=(self.family, 16, "bold"))
        style.configure("Status.TLabel", foreground="#555")
        style.configure("Accent.TButton", font=(self.family, 11, "bold"))
        style.configure("Treeview", font=(self.family, 10), rowheight=28)
        style.configure("Treeview.Heading", font=(self.family, 10, "bold"))

    # -------------------------------------------------------------------- UI
    def _build_ui(self):
        header = ttk.Frame(self.root, padding=(14, 12, 14, 2))
        header.pack(fill="x")
        ttk.Label(header, text="CLIP_Jittor · CIFAR-100 图像分类演示",
                  style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="零样本推理 · 概率分布 · 基线/复现对照 · 优化对比",
                  style="Subtitle.TLabel").pack(side="left", padx=(14, 0), pady=(8, 0))

        ttk.Label(self.root, textvariable=self.status_var, style="Status.TLabel",
                  relief="sunken", anchor="w", padding=(8, 4)).pack(side="bottom", fill="x")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        self._build_analysis_tab()
        self._build_data_tab()
        self._build_comparison_tab()
        self._build_optimization_tab()

    def _build_analysis_tab(self):
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="单图推理")
        tab.columnconfigure(0, weight=0, minsize=390)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab, width=400)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.pack_propagate(False)
        right = ttk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=3)
        right.columnconfigure(1, weight=4)
        right.rowconfigure(0, weight=1)

        # ---- 输入图像 ----
        ttk.Label(left, text="输入图像", style="Section.TLabel").pack(anchor="w")
        self.preview = tk.Canvas(left, width=360, height=240, bg="#eef2f7",
                                 highlightthickness=1, highlightbackground="#cbd5e1",
                                 cursor="hand2")
        self.preview.pack(fill="x", pady=(4, 4))
        self.preview.bind("<Button-1>", lambda _event: self.choose_image())
        self.preview.create_text(180, 120, text="点击这里选择图片\npng / jpg / bmp / webp",
                                 fill="#64748b", font=(self.family, 10), tags="placeholder",
                                 justify="center")
        self.image_info = ttk.Label(left, text="尚未选择图片（点「随机真实样本」或点击画布选本地图片）",
                                    style="Subtitle.TLabel", wraplength=380, justify="left")
        self.image_info.pack(anchor="w", pady=(0, 6))

        # ---- 示例图：优先从本地 CIFAR-100 test 抽真实图片，没有数据时退回合成示意图 ----
        sample_row = ttk.Frame(left)
        sample_row.pack(fill="x", pady=(0, 10))
        if self.dataset is not None:
            ttk.Button(sample_row, text="随机真实样本", width=14,
                       command=self.load_random_sample).pack(side="left")
            ttk.Label(sample_row, text="共 10000 张",
                      style="Subtitle.TLabel").pack(side="left", padx=(8, 0))
        else:
            ttk.Label(sample_row, text="示例图").pack(side="left", padx=(0, 4))
            for text, key in (("山景", "landscape"), ("红果", "fruit"), ("蓝车", "vehicle")):
                ttk.Button(sample_row, text=text, width=6,
                           command=lambda k=key: self.load_image(self.samples[k])).pack(
                    side="left", padx=(0, 4))

        # ---- 模型设置 ----
        settings = ttk.LabelFrame(left, text="模型设置", padding=4)
        settings.pack(fill="x")
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="路径").grid(row=0, column=0, sticky="w", pady=1)
        ttk.Entry(settings, textvariable=self.weights_var, width=20).grid(
            row=0, column=1, columnspan=2, sticky="ew", padx=(6, 4), pady=1)
        ttk.Button(settings, text="浏览", width=5,
                   command=self._browse_weights).grid(row=0, column=3, sticky="w", pady=1)
        ttk.Label(settings, text="设备").grid(row=1, column=0, sticky="w", pady=1)
        device_box = ttk.Combobox(settings, textvariable=self.device_var, values=("cpu", "cuda"),
                                  state="readonly", width=7)
        device_box.grid(row=1, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Label(settings, text="留空 = 占位演示（分数为假）",
                  style="Subtitle.TLabel").grid(row=1, column=2, columnspan=2, sticky="w",
                                                padx=(6, 0), pady=1)
        text_row = ttk.Frame(settings)
        text_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=2)
        length_box = ttk.Combobox(text_row, textvariable=self.text_length_var,
                                  values=("auto", "10", "12", "16", "32"), width=6,
                                  state="normal" if self.short_text_var.get() else "disabled")
        ttk.Checkbutton(text_row, text="短提示词加速", variable=self.short_text_var,
                        command=lambda: length_box.configure(
                            state="normal" if self.short_text_var.get() else "disabled")
                        ).pack(side="left")
        ttk.Label(text_row, text="计算长度").pack(side="left", padx=(14, 6))
        length_box.pack(side="left")

        # ---- 操作按钮 ----
        button_row = ttk.Frame(left)
        button_row.pack(fill="x", pady=(8, 0))
        self.predict_button = ttk.Button(button_row, text="开始推理", style="Accent.TButton",
                                         command=self._on_predict)
        self.predict_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(button_row, text="清空", width=6, command=self._clear).pack(side="left")

        # ---- 预测结果 ----
        result_frame = ttk.LabelFrame(left, text="预测结果", padding=6)
        result_frame.pack(fill="x", pady=(8, 0))
        self.result_label = ttk.Label(result_frame, textvariable=self.result_var,
                                      style="Neutral.TLabel")
        self.result_label.pack(anchor="w")
        ttk.Label(result_frame, textvariable=self.prob_var, wraplength=372,
                  justify="left").pack(anchor="w", pady=(4, 0))

        # ---- 右侧两张图：概率分布 + 输入显著性可视化 ----
        probability_frame = ttk.LabelFrame(right, text="概率分布（Top-5）", padding=4)
        probability_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        attn_frame = ttk.LabelFrame(right, text="输入显著性可视化", padding=4)
        attn_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        self.prob_figure = Figure(figsize=(3.4, 4.0), dpi=100)
        self.prob_canvas = FigureCanvasTkAgg(self.prob_figure, master=probability_frame)
        self.prob_canvas.get_tk_widget().pack(fill="both", expand=True)

        attn_bar = ttk.Frame(attn_frame)
        attn_bar.pack(fill="x", pady=(0, 2))
        self.attn_note = ttk.Label(attn_bar, text="7×7 patch 输入梯度显著性",
                                   style="Subtitle.TLabel")
        self.attn_note.pack(side="left", padx=4)
        self.attn_figure = Figure(figsize=(4.4, 3.8), dpi=100)
        self.attn_canvas = FigureCanvasTkAgg(self.attn_figure, master=attn_frame)
        self.attn_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_data_tab(self):
        """第二页：单图数据的多种可视化 —— 得分曲线、概率排序/累计曲线、诊断指标。"""
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="数据可视化")

        charts = ttk.Frame(tab)
        charts.pack(fill="both", expand=True)
        charts.columnconfigure(0, weight=1)
        charts.columnconfigure(1, weight=1)
        charts.rowconfigure(0, weight=1)
        score_frame = ttk.LabelFrame(charts, text="全部类别得分分布（100 类，降序）", padding=4)
        score_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        cum_frame = ttk.LabelFrame(charts, text="概率排序与累计置信度", padding=4)
        cum_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.score_figure = Figure(figsize=(4.6, 3.6), dpi=100)
        self.score_canvas = FigureCanvasTkAgg(self.score_figure, master=score_frame)
        self.score_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.cum_figure = Figure(figsize=(4.6, 3.6), dpi=100)
        self.cum_canvas = FigureCanvasTkAgg(self.cum_figure, master=cum_frame)
        self.cum_canvas.get_tk_widget().pack(fill="both", expand=True)

        diag_frame = ttk.LabelFrame(tab, text="单图诊断指标", padding=8)
        diag_frame.pack(fill="x", pady=(10, 0))
        # 固定诊断区高度，避免某些系统字体行高较大时第二行数值被裁掉。
        diag_frame.configure(height=170)
        diag_frame.grid_propagate(False)
        labels = [
            ("top1", "Top-1 置信度"), ("top5_sum", "Top-5 累计概率"),
            ("margin", "Top1−Top2 间隔"), ("entropy", "预测熵（bit）"),
            ("perplexity", "困惑度（有效类别数）"), ("logit_range", "logit 最高 / 最低"),
            ("latency", "推理耗时"), ("backend", "后端"),
        ]
        for index, (key, label) in enumerate(labels):
            row, col = divmod(index, 4)
            cell = ttk.Frame(diag_frame)
            cell.grid(row=row, column=col, sticky="w", padx=(0, 26), pady=3)
            ttk.Label(cell, text=label, style="Subtitle.TLabel").pack(anchor="w")
            ttk.Label(cell, textvariable=self.diag_vars[key]).pack(anchor="w")

    def _build_comparison_tab(self):
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="结果对照")

        toolbar = ttk.Frame(tab)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(toolbar, text="基线目录").pack(side="left")
        self.baseline_var = tk.StringVar(value="runs/torch-full")
        ttk.Entry(toolbar, textvariable=self.baseline_var, width=22).pack(side="left", padx=(6, 10))
        ttk.Label(toolbar, text="复现目录").pack(side="left")
        self.candidate_var = tk.StringVar(value="runs/jittor-full")
        ttk.Entry(toolbar, textvariable=self.candidate_var, width=22).pack(side="left", padx=(6, 10))
        ttk.Button(toolbar, text="刷新对比", style="Accent.TButton",
                   command=self._refresh_comparison).pack(side="left")
        self.compare_status = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.compare_status,
                  style="Subtitle.TLabel").pack(anchor="w", pady=(0, 6))

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="x")
        columns = ("metric", "baseline", "candidate", "delta")
        self.compare_table = ttk.Treeview(table_frame, columns=columns, show="headings", height=8)
        headings = {"metric": "指标", "baseline": "OpenCLIP 基线", "candidate": "Jittor 复现",
                    "delta": "差值 / 备注"}
        widths = {"metric": 250, "baseline": 170, "candidate": 170, "delta": 170}
        for column in columns:
            self.compare_table.heading(column, text=headings[column])
            self.compare_table.column(column, width=widths[column], anchor="center")
        self.compare_table.pack(side="left", fill="x", expand=True)
        table_scroll = ttk.Scrollbar(table_frame, orient="vertical",
                                     command=self.compare_table.yview)
        table_scroll.pack(side="right", fill="y")
        self.compare_table.configure(yscrollcommand=table_scroll.set)
        self.compare_table.tag_configure("missing", foreground="#999")

        chart_frame = ttk.Frame(tab)
        chart_frame.pack(fill="both", expand=True, pady=(10, 0))
        self.compare_figure = Figure(figsize=(8.0, 3.6), dpi=100)
        self.compare_canvas = FigureCanvasTkAgg(self.compare_figure, master=chart_frame)
        self.compare_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_optimization_tab(self):
        """第四页：固定 77 / 动态裁剪 / 分组去 PAD 的优化前后对照。"""
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="优化对比")

        toolbar = ttk.Frame(tab)
        toolbar.pack(fill="x", pady=(0, 6))
        ttk.Label(toolbar, text="对照目录").pack(side="left")
        ttk.Entry(toolbar, textvariable=self.optimization_dir_var, width=46).pack(
            side="left", padx=(6, 8))
        ttk.Button(toolbar, text="浏览", width=6,
                   command=self._browse_optimization_dir).pack(side="left", padx=(0, 6))
        ttk.Button(toolbar, text="刷新对比", style="Accent.TButton",
                   command=self._refresh_optimization).pack(side="left")

        self.optimization_status = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.optimization_status, style="Subtitle.TLabel",
                  wraplength=1160, justify="left").pack(anchor="w", pady=(0, 4))
        self.optimization_headline = tk.StringVar(value="尚未加载优化实验数据")
        ttk.Label(tab, textvariable=self.optimization_headline,
                  style="Optimization.TLabel").pack(anchor="w", pady=(0, 4))

        table_frame = ttk.Frame(tab)
        table_frame.pack(side="bottom", fill="x", pady=(6, 0))
        columns = ("metric", "fixed", "trim", "grouped")
        self.optimization_table = ttk.Treeview(table_frame, columns=columns,
                                               show="headings", height=10)
        headings = {"metric": "指标", "fixed": "原始固定 77",
                    "trim": "动态裁剪", "grouped": "分组去 PAD"}
        widths = {"metric": 300, "fixed": 240, "trim": 240, "grouped": 260}
        for column in columns:
            self.optimization_table.heading(column, text=headings[column])
            self.optimization_table.column(column, width=widths[column], anchor="center")
        self.optimization_table.column("metric", anchor="w")
        self.optimization_table.pack(side="left", fill="x", expand=True)
        table_scroll = ttk.Scrollbar(table_frame, orient="vertical",
                                     command=self.optimization_table.yview)
        table_scroll.pack(side="right", fill="y")
        self.optimization_table.configure(yscrollcommand=table_scroll.set)
        self.optimization_table.tag_configure("best", foreground="#166534")

        chart_frame = ttk.Frame(tab)
        chart_frame.pack(fill="both", expand=True, pady=(2, 0))
        self.optimization_figure = Figure(figsize=(9.5, 2.4), dpi=100)
        self.optimization_canvas = FigureCanvasTkAgg(self.optimization_figure,
                                                     master=chart_frame)
        self.optimization_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------------------------------------------------------------- 文件选择
    def choose_image(self):
        filename = filedialog.askopenfilename(
            title="选择要预测的图片",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.webp *.gif *.tif *.tiff"),
                       ("所有文件", "*.*")],
        )
        if filename:
            self.load_image(Path(filename))

    def _browse_weights(self):
        filename = filedialog.askopenfilename(
            title="选择 Jittor 权重文件",
            filetypes=[("权重文件", "*.npz *.safetensors"), ("所有文件", "*.*")],
        )
        if filename:
            self.weights_var.set(filename)

    def _browse_optimization_dir(self):
        current = self.optimization_dir_var.get().strip()
        initial = current if current and Path(current).expanduser().is_dir() else str(ROOT)
        folder = filedialog.askdirectory(
            title="选择优化对照结果目录（含 summary.json）", initialdir=initial)
        if folder:
            self.optimization_dir_var.set(folder)
            self._refresh_optimization()

    def load_random_sample(self):
        """从本地 CIFAR-100 test 里随机抽一张真实 32×32 图片，存成 PNG 交给统一流程。"""
        if self.dataset is None:
            return
        total = len(self.dataset)
        index = self.rng.randrange(total)
        if total > 1 and index == self.last_sample_index:
            index = (index + 1) % total
        self.last_sample_index = index
        # CIFAR 每行按 R/G/B 三个 32×32 通道依次存放，必须先重塑成 [3,32,32] 再转成 HWC。
        pixels = self.dataset.data[index].reshape(3, 32, 32).transpose(1, 2, 0)
        image_path = self.sample_dir / f"cifar_test_{index:05d}.png"
        Image.fromarray(np.ascontiguousarray(pixels)).save(image_path)
        label = self.class_names[int(self.dataset.labels[index])]
        prompt = self.prompt_template.format(class_name=label.replace("_", " "))
        info = (f"真实类别：{label} · CIFAR-100 test 第 {index} 号\n"
                f"提示词：{prompt}")
        self.load_image(image_path, info_text=info)

    def load_image(self, path, info_text=None):
        """显示图片预览并立即发起一次推理（后台线程，界面不卡）。"""
        path = Path(path)
        try:
            with Image.open(path) as image:
                width, height = image.size
                preview = image.convert("RGB")
                if max(width, height) < 160:
                    # CIFAR 原始只有 32×32，这里用和模型输入一致的双三次放大到 224，
                    # 预览看到的就是模型实际看到的画面（不是额外的锐化或修复）。
                    preview = preview.resize((224, 224), Image.Resampling.BICUBIC)
                preview.thumbnail((340, 220), Image.Resampling.LANCZOS)
        except Exception as exc:  # 图片损坏或不是图片
            messagebox.showerror("无法打开图片", f"{path.name}\n{type(exc).__name__}: {exc}")
            return

        self.current_photo = ImageTk.PhotoImage(preview)
        self.preview.delete("all")
        self.preview.create_image(180, 120, image=self.current_photo)
        if info_text is None:
            info_text = f"{path.name} · {width}×{height} 像素\n{path.parent}"
        self.image_info.configure(text=info_text)
        self.image_path = path
        self._start_prediction()

    def _clear(self):
        self.image_path = None
        self.request_id += 1  # 丢弃还在路上的旧结果
        self.preview.delete("all")
        self.preview.create_text(180, 120, text="点击这里选择图片\npng / jpg / bmp / webp",
                                 fill="#64748b", font=(self.family, 10), justify="center")
        self.image_info.configure(text="尚未选择图片（点「随机真实样本」或点击画布选本地图片）")
        self.result_var.set("等待输入")
        self.result_label.configure(style="Neutral.TLabel")
        self.prob_var.set("")
        self.last_prediction = None
        self.last_image_path = None
        for var in self.diag_vars.values():
            var.set("—")
        self.attn_note.configure(text="")
        self._draw_empty_plots()
        self.status_var.set("就绪")

    # ---------------------------------------------------------------- 推理流程
    def _resolve_predictor(self, weights_text, device, short_text=None):
        """路径留空 -> 占位后端；填写了权重 -> 构建或复用 Jittor 后端。"""
        text = str(weights_text).strip()
        if not text:
            return DemoPredictor(self.class_names)
        path = _resolve_path(text)
        if not path.exists():
            raise FileNotFoundError(f"权重文件不存在：{path}")
        key = (str(path.resolve()), device)
        if key not in self.predictor_cache:
            self.predictor_cache[key] = JittorPredictor(
                path, device=device, class_names=self.class_names, short_text=short_text)
        else:
            self.predictor_cache[key].set_text_length(short_text)
        return self.predictor_cache[key]

    def _start_prediction(self):
        """在后台线程里取后端并推理；结果通过 queue 交回主线程绘制。"""
        if self.image_path is None:
            messagebox.showwarning("提示", "请先选择一张图片。")
            return
        self.request_id += 1
        request_id = self.request_id
        image_path = self.image_path
        weights_text = self.weights_var.get()
        device = self.device_var.get()

        self.predict_button.configure(state="disabled")
        self.root.config(cursor="watch")
        self.status_var.set("正在加载模型并推理……")
        self.root.update_idletasks()

        # 首次填了权重时在主线程里加载 Jittor 模型：模型初始化/算子编译会拉起子进程，
        # 放在后台线程里在部分 Linux 环境会被 SIGCHLD 提前打断；加载完后的单张推理仍走后台线程。
        predictor = None
        if str(weights_text).strip():
            try:
                short_text = (parse_short_text(self.text_length_var.get().strip())
                              if self.short_text_var.get() else None)
                predictor = self._resolve_predictor(weights_text, device, short_text)
            except Exception as exc:  # 后端异常不让界面崩掉
                self._show_error(request_id, exc, image_path)
                return
            self.status_var.set("正在推理……")
            self.root.update_idletasks()

        def worker():
            try:
                current = (predictor if predictor is not None
                           else self._resolve_predictor(weights_text, device))
                prediction = current.predict(image_path)
            except Exception as exc:  # 后端异常不让界面崩掉
                self.queue.put(("error", request_id, exc, image_path))
            else:
                self.queue.put(("result", request_id, prediction, current.is_demo,
                                current.label, image_path))

        threading.Thread(target=worker, daemon=True).start()

    def _on_predict(self):
        self._start_prediction()

    def _poll_queue(self):
        """在主线程轮询后台结果：tkinter 控件只能在主线程里更新。"""
        try:
            while True:
                message = self.queue.get_nowait()
                kind = message[0]
                if kind == "result":
                    _, request_id, prediction, is_demo, label, image_path = message
                    self._show_result(request_id, prediction, is_demo, label, image_path)
                elif kind == "error":
                    _, request_id, exc, image_path = message
                    self._show_error(request_id, exc, image_path)
        except queue.Empty:
            pass
        try:
            self.root.after(50, self._poll_queue)
        except tk.TclError:
            pass  # 窗口已销毁

    def _show_result(self, request_id, prediction, is_demo, label, image_path):
        if request_id != self.request_id:
            return  # 期间又选了别的图，丢弃旧结果
        self.root.config(cursor="")
        self.predict_button.configure(state="normal")

        top_id = int(prediction.class_ids[0])
        top_name = self.class_names[top_id].replace("_", " ")
        top_prob = float(prediction.probabilities[0])
        self.result_var.set(f"{top_name}    {top_prob:.2%}")
        self.result_label.configure(style="Result.TLabel")
        self.prob_var.set(
            f"耗时 {prediction.latency_ms:.1f} ms · "
            + ("占位演示（分数为假）" if is_demo else f"后端：{label}")
        )
        self._update_diagnostics(prediction, is_demo, label)
        self.last_prediction = prediction
        self.last_image_path = Path(image_path)
        self._draw_probability(prediction)
        self._draw_scores(prediction)
        self._draw_cumulative(prediction)
        self._redraw_saliency()
        self.status_var.set(
            f"{label} 推理完成 | Top-1 {top_name} {top_prob:.2%} | "
            f"{prediction.latency_ms:.1f} ms | {Path(image_path).name}"
        )

    def _show_error(self, request_id, exc, image_path):
        if request_id != self.request_id:
            return
        self.root.config(cursor="")
        self.predict_button.configure(state="normal")
        self.status_var.set(f"推理失败：{type(exc).__name__}: {exc}")
        messagebox.showerror(
            "推理失败",
            f"{type(exc).__name__}: {exc}\n\n"
            "若填写了权重路径，请确认已安装 Jittor，且 C 的 tokenizer.py、D 的 create_model 已合入；\n"
            "把「路径」清空则使用占位演示后端。",
        )

    # ---------------------------------------------------------------- 诊断指标
    def _update_diagnostics(self, prediction, is_demo, label):
        probabilities = softmax(prediction.scores)
        entropy = float(-np.sum(probabilities * np.log2(np.maximum(probabilities, 1e-300))))
        top = np.asarray(prediction.probabilities, dtype=float)
        margin = float(top[0] - top[1]) if len(top) > 1 else 0.0
        scores = np.asarray(prediction.scores, dtype=float)
        self.diag_vars["top1"].set(f"{top[0]:.2%}")
        self.diag_vars["top5_sum"].set(f"{float(top.sum()):.2%}")
        self.diag_vars["margin"].set(f"{margin:.2%}")
        self.diag_vars["entropy"].set(f"{entropy:.3f}（最大 {np.log2(len(scores)):.2f}）")
        self.diag_vars["perplexity"].set(f"{2.0 ** entropy:.1f} / {len(scores)} 类")
        self.diag_vars["logit_range"].set(f"{scores.max():.2f} / {scores.min():.2f}")
        self.diag_vars["latency"].set(f"{prediction.latency_ms:.1f} ms")
        self.diag_vars["backend"].set("占位演示（分数为假）" if is_demo else label)
        self.attn_note_text = "占位（假）" if is_demo else ""

    # -------------------------------------------------------------------- 图表
    def _draw_empty_plots(self):
        self.prob_figure.clear()
        axis = self.prob_figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Select an image to start\nTop-5 probability appears here",
                  ha="center", va="center", transform=axis.transAxes, fontsize=11, color="#777")
        self.prob_canvas.draw_idle()

        self.score_figure.clear()
        axis = self.score_figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, "All 100 class scores appear here",
                  ha="center", va="center", transform=axis.transAxes, fontsize=11, color="#777")
        self.score_canvas.draw_idle()

        self.cum_figure.clear()
        axis = self.cum_figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Sorted probability & cumulative confidence appear here",
                  ha="center", va="center", transform=axis.transAxes, fontsize=10, color="#777")
        self.cum_canvas.draw_idle()
        self._draw_empty_attn()

    def _draw_empty_attn(self):
        self.attn_figure.clear()
        axis = self.attn_figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Select an image to see\ninput gradient saliency map",
                  ha="center", va="center", transform=axis.transAxes, fontsize=11, color="#777")
        self.attn_canvas.draw_idle()

    def _draw_probability(self, prediction):
        names = [self.class_names[int(cid)].replace("_", " ") for cid in prediction.class_ids]
        probs = np.asarray(prediction.probabilities, dtype=float) * 100.0
        self.prob_figure.clear()
        axis = self.prob_figure.add_subplot(111)
        positions = np.arange(len(names))[::-1]
        colors = ["#2563eb", "#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe"][:len(names)]
        bars = axis.barh(positions, probs, color=colors, height=0.62)
        axis.set_yticks(positions)
        axis.set_yticklabels(names, fontsize=8.5)
        axis.set_xlim(0, max(float(probs.max()), 1.0) * 1.45)
        axis.set_xlabel("Probability (%)", fontsize=9)
        axis.set_title("Top-5 probability", fontsize=10)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, probs):
            axis.text(bar.get_width() + max(float(probs.max()), 1.0) * 0.025,
                      bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
                      va="center", fontsize=8)
        self.prob_figure.subplots_adjust(left=0.42, right=0.87, top=0.88, bottom=0.14)
        self.prob_canvas.draw_idle()

    def _draw_scores(self, prediction):
        """把 100 个类别的原始得分降序画成曲线，并标出 Top-3。"""
        scores = np.asarray(prediction.scores, dtype=float)
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        ranks = np.arange(1, len(sorted_scores) + 1)
        self.score_figure.clear()
        axis = self.score_figure.add_subplot(111)
        axis.plot(ranks, sorted_scores, color="#2563eb", linewidth=1.5, label="All classes")
        axis.scatter(ranks[:5], sorted_scores[:5], color="#dc2626", s=22, zorder=3,
                     label="Top-5")
        # 只标第 1 名：前几名横坐标相邻、得分接近，多标文字会叠在一起。
        top_name = self.class_names[int(order[0])].replace("_", " ")
        axis.annotate(f"#1 {top_name}", (ranks[0], sorted_scores[0]),
                      textcoords="offset points", xytext=(12, -3),
                      fontsize=8.5, color="#b91c1c")
        axis.set_xlabel("Class rank (sorted by score)", fontsize=9)
        axis.set_ylabel("Logit", fontsize=9)
        axis.set_title("All 100 class scores", fontsize=10)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.25)
        axis.legend(loc="lower left", fontsize=8, frameon=False)
        self.score_figure.subplots_adjust(left=0.17, right=0.96, top=0.88, bottom=0.16)
        self.score_canvas.draw_idle()

    def _draw_cumulative(self, prediction):
        """概率降序柱（取前 20 类）+ 累计置信度折线。"""
        probabilities = softmax(prediction.scores)
        order = np.argsort(-probabilities, kind="stable")
        sorted_probs = probabilities[order] * 100.0
        cumulative = np.cumsum(sorted_probs)
        shown = min(20, len(sorted_probs))
        ranks = np.arange(1, shown + 1)
        self.cum_figure.clear()
        axis = self.cum_figure.add_subplot(111)
        bars = axis.bar(ranks, sorted_probs[:shown], color="#93c5fd", width=0.7,
                        label="Probability")
        axis.set_xlim(0.3, shown + 0.7)
        axis.set_xticks(list(range(1, shown + 1, 2)))
        axis.set_xlabel("Class rank", fontsize=9)
        axis.set_ylabel("Probability (%)", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.25)
        twin = axis.twinx()
        twin.plot(ranks, cumulative[:shown], color="#dc2626", marker="o", markersize=3,
                  linewidth=1.4, label="Cumulative")
        twin.set_ylim(0, 105)
        twin.set_ylabel("Cumulative (%)", fontsize=9, color="#dc2626")
        twin.tick_params(axis="y", labelsize=8, colors="#dc2626")
        top5_sum = float(cumulative[min(4, len(cumulative) - 1)])
        twin.axhline(top5_sum, color="#dc2626", linestyle=":", linewidth=0.9, alpha=0.6)
        twin.annotate(f"Top-5: {top5_sum:.1f}%", (ranks[min(4, shown - 1)], top5_sum),
                      textcoords="offset points", xytext=(10, -16), fontsize=8, color="#b91c1c")
        axis.set_title("Sorted probability & cumulative confidence", fontsize=10)
        handles = [bars, twin.lines[0]]
        axis.legend(handles, ["Probability", "Cumulative"], loc="center right",
                    bbox_to_anchor=(1.0, 0.32), fontsize=8, frameon=False)
        self.cum_figure.subplots_adjust(left=0.14, right=0.86, top=0.88, bottom=0.24)
        self.cum_canvas.draw_idle()

    # ------------------------------------------------------------- 输入显著性
    def _redraw_saliency(self):
        if self.last_prediction is None:
            self._draw_empty_attn()
            return
        source = getattr(self, "attn_note_text", "")
        note = "7×7 patch 输入梯度显著性"
        self.attn_note.configure(text=f"{note} · {source}" if source else note)
        self._draw_heatmap(self.last_prediction)

    def _draw_heatmap(self, prediction):
        """左：预处理后的 224×224 输入；右：7×7 patch 显著性热力图叠加在原图上。"""
        self.attn_figure.clear()
        grid = prediction.grid
        if grid is None:
            axis = self.attn_figure.add_subplot(111)
            axis.set_axis_off()
            axis.text(0.5, 0.5, "Saliency map unavailable\n(model gradient could not be computed)",
                      ha="center", va="center", transform=axis.transAxes, fontsize=10,
                      color="#777")
            self.attn_canvas.draw_idle()
            return
        try:
            with Image.open(self.last_image_path) as image:
                image_array = np.asarray(image.convert("RGB").resize((224, 224),
                                                                     Image.Resampling.BICUBIC),
                                         dtype=np.float32) / 255.0
        except Exception:
            image_array = np.zeros((224, 224, 3), dtype=np.float32)
        axis_left, axis_right = self.attn_figure.subplots(1, 2)
        axis_left.imshow(image_array)
        axis_left.set_title("Input 224×224", fontsize=9)
        axis_left.set_axis_off()
        axis_right.imshow(image_array)
        grid_array = np.asarray(grid, dtype=np.float32)
        overlay = axis_right.imshow(grid_array, cmap="jet", alpha=0.5, interpolation="bilinear",
                                    extent=(0, 224, 224, 0), vmin=0.0, vmax=1.0)
        axis_right.set_title("Patch saliency 7×7", fontsize=9)
        axis_right.set_axis_off()
        colorbar = self.attn_figure.colorbar(overlay, ax=axis_right, fraction=0.05, pad=0.02,
                                             ticks=[0.0, 0.5, 1.0])
        colorbar.ax.tick_params(labelsize=7)
        self.attn_figure.subplots_adjust(left=0.02, right=0.88, top=0.86, bottom=0.03, wspace=0.12)
        self.attn_canvas.draw_idle()

    # ------------------------------------------------------------------ 结果对照
    def _refresh_comparison(self):
        baseline_dir = _resolve_path(self.baseline_var.get())
        candidate_dir = _resolve_path(self.candidate_var.get())
        base_meta = _read_metrics(baseline_dir)
        cand_meta = _read_metrics(candidate_dir)

        report = None
        problem = None
        if base_meta is not None and cand_meta is not None:
            try:
                report = compare_runs(baseline_dir, candidate_dir)
            except Exception as exc:  # 实验条件不一致、文件缺失等
                problem = exc

        table = self.compare_table
        table.delete(*table.get_children())

        def put(metric, base, cand, delta="—", missing=False):
            table.insert("", "end", values=(metric, base, cand, delta),
                         tags=("missing",) if missing else ())

        def pct(meta, key):
            if meta is None:
                return "—"
            value = (meta.get("accuracy_pct") or {}).get(key)
            return "—" if value is None else f"{float(value):.2f}"

        if report is not None:
            ref, test, delta = report["reference_pct"], report["candidate_pct"], report["delta_pp"]
            put("样本数", str(report["samples"]), str(report["samples"]))
            put("Top-1 (%)", f"{ref['top1']:.2f}", f"{test['top1']:.2f}", f"{delta['top1']:+.2f} 百分点")
            put("Top-5 (%)", f"{ref['top5']:.2f}", f"{test['top5']:.2f}", f"{delta['top5']:+.2f} 百分点")
            put("Top-1 预测一致率 (%)", "—", f"{report['top1_agreement_pct']:.2f}")
            put("固定样本 logits 最大绝对误差", "—", f"{report['golden']['logits']['max_abs']:.3g}")
            put("固定样本图像特征最大绝对误差", "—", f"{report['golden']['image_features']['max_abs']:.3g}")
            put("固定样本文本特征最大绝对误差", "—", f"{report['golden']['text_features']['max_abs']:.3g}")
            put("全部 logits 最大绝对误差", "—", f"{report['logits']['max_abs']:.3g}")
            self.compare_status.set(f"基线 {baseline_dir.name} ↔ 复现 {candidate_dir.name}：条件校验通过")
        else:
            put("样本数", str(base_meta.get("samples", "—")) if base_meta else "—",
                str(cand_meta.get("samples", "—")) if cand_meta else "—",
                missing=base_meta is None and cand_meta is None)
            for label, key in (("Top-1 (%)", "top1"), ("Top-5 (%)", "top5")):
                base_text, cand_text, delta_text = pct(base_meta, key), pct(cand_meta, key), "—"
                if base_text != "—" and cand_text != "—":
                    delta_text = f"{float(cand_text) - float(base_text):+.2f} 百分点"
                put(label, base_text, cand_text, delta_text,
                    missing=base_text == "—" and cand_text == "—")
            for label in ("Top-1 预测一致率 (%)", "固定样本 logits 最大绝对误差",
                          "固定样本图像特征最大绝对误差", "固定样本文本特征最大绝对误差",
                          "全部 logits 最大绝对误差"):
                put(label, "—", "—", "—", missing=True)
            if problem is not None:
                self.compare_status.set(f"对照失败：{problem}")
            elif base_meta is None and cand_meta is None:
                self.compare_status.set("未找到结果目录（需要 metrics.json）")
            elif cand_meta is None:
                self.compare_status.set(f"仅找到基线 {baseline_dir.name}；复现 {candidate_dir.name} 尚未生成")
            elif base_meta is None:
                self.compare_status.set(f"仅找到复现 {candidate_dir.name}；基线 {baseline_dir.name} 不存在")
            else:
                self.compare_status.set("对照未执行")

        series = []
        if report is not None:
            series.append(("OpenCLIP baseline", report["reference_pct"]["top1"],
                           report["reference_pct"]["top5"], MODE_COLORS["baseline"]))
            series.append(("Jittor reproduction", report["candidate_pct"]["top1"],
                           report["candidate_pct"]["top5"], MODE_COLORS["candidate"]))
        else:
            for meta, label, key in ((base_meta, "OpenCLIP baseline", "baseline"),
                                     (cand_meta, "Jittor reproduction", "candidate")):
                if meta and meta.get("accuracy_pct"):
                    series.append((label, float(meta["accuracy_pct"]["top1"]),
                                   float(meta["accuracy_pct"]["top5"]), MODE_COLORS[key]))
        self._draw_comparison(series)

    def _draw_comparison(self, series):
        self.compare_figure.clear()
        axis = self.compare_figure.add_subplot(111)
        if not series:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "No results yet\nRun baseline / Jittor evaluation first",
                      ha="center", va="center", transform=axis.transAxes, fontsize=12, color="#777")
            self.compare_canvas.draw_idle()
            return
        centers = np.arange(2)
        width = 0.8 / max(1, len(series))
        for index, (label, top1, top5, color) in enumerate(series):
            offset = (index - (len(series) - 1) / 2) * width
            bars = axis.bar(centers + offset, [top1, top5], width=width * 0.9,
                            label=label, color=color)
            for bar in bars:
                axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                          f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(centers)
        axis.set_xticklabels(["Top-1 (%)", "Top-5 (%)"])
        axis.set_ylim(0, 105)
        axis.set_ylabel("Accuracy (%)")
        axis.set_title("CIFAR-100 test accuracy: OpenCLIP baseline vs Jittor reproduction")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                    ncol=len(series), frameon=False)
        axis.grid(axis="y", alpha=0.25)
        self.compare_figure.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.24)
        self.compare_canvas.draw_idle()

    # ------------------------------------------------------------------ 优化对比
    def _refresh_optimization(self):
        table = self.optimization_table
        table.delete(*table.get_children())
        raw = self.optimization_dir_var.get().strip()
        if not raw:
            self.optimization_view = None
            self.optimization_headline.set("尚未加载优化实验数据")
            self.optimization_status.set(
                "请选择包含 summary.json 的对照目录"
                "（默认：docs/optimization/three_methods_cmp_full）")
            self._draw_optimization(None)
            return
        try:
            summary, summary_path = load_optimization_summary(_resolve_path(raw))
            view = build_optimization_view(summary)
        except Exception as exc:
            self.optimization_view = None
            self.optimization_headline.set("优化对照数据未加载")
            self.optimization_status.set(f"读取失败：{type(exc).__name__}: {exc}")
            self._draw_optimization(None)
            return

        self.optimization_view = view
        env = view["env"]
        highlight = {"文本编码加速比", "端到端加速比 / 耗时减少"}
        for metric, values in view["rows"]:
            self.optimization_table.insert(
                "", "end", values=(metric, *values),
                tags=("best",) if metric in highlight else ())
        self.optimization_headline.set(view["headline"])
        self.optimization_status.set(
            f"来源：{summary_path.parent.name}/summary.json · "
            f"{env['samples']:,} 张图 / {env['prompts']} 条提示词 · "
            f"{env['device'].upper()} {env['precision'].upper()} · {env['threads']} 线程 · "
            f"OpenCLIP {env['open_clip']} / PyTorch {env['torch']}\n"
            f"口径：文本编码含裁剪/分组和顺序恢复、不含分词；端到端含读图/预处理/图文编码/打分，"
            f"不含模型加载、指标统计与导出。"
        )
        self._draw_optimization(view)

    def _draw_optimization(self, view):
        self.optimization_figure.clear()
        if view is None:
            axis = self.optimization_figure.add_subplot(111)
            axis.set_axis_off()
            axis.text(0.5, 0.5,
                      "No optimization summary loaded\nSelect a folder containing summary.json",
                      ha="center", va="center", transform=axis.transAxes,
                      fontsize=12, color="#777")
            self.optimization_canvas.draw_idle()
            return

        axis_text, axis_pipe = self.optimization_figure.subplots(1, 2)
        modes = view["modes"]
        chart_labels = {"fixed": "Fixed 77", "trim": "Trim", "grouped": "Grouped"}
        labels = [chart_labels[mode["key"]] for mode in modes]
        colors = [OPTIMIZATION_COLORS[mode["key"]] for mode in modes]
        text_ms = [mode["text_ms"] for mode in modes]
        pipeline_s = [mode["pipeline_s"] for mode in modes]

        bars = axis_text.bar(range(len(modes)), text_ms, color=colors, width=0.62)
        axis_text.set_title("Text encoding median (ms)", fontsize=10)
        axis_text.set_ylabel("Milliseconds", fontsize=9)
        axis_text.set_xticks(range(len(modes)), labels, fontsize=8.5)
        axis_text.set_ylim(0, max(text_ms) * 1.28)
        for bar, mode in zip(bars, modes):
            axis_text.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(text_ms) * 0.03,
                f"{mode['text_ms']:.1f} ms\n{mode['text_speedup']:.2f}×",
                ha="center", va="bottom", fontsize=8)

        bars = axis_pipe.bar(range(len(modes)), pipeline_s, color=colors, width=0.62)
        axis_pipe.set_title("10,000-image pipeline median (s)", fontsize=10)
        axis_pipe.set_ylabel("Seconds", fontsize=9)
        axis_pipe.set_xticks(range(len(modes)), labels, fontsize=8.5)
        axis_pipe.set_ylim(0, max(pipeline_s) * 1.28)
        for bar, mode in zip(bars, modes):
            axis_pipe.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(pipeline_s) * 0.03,
                f"{mode['pipeline_s']:.2f} s\n{mode['pipeline_speedup']:.3f}×",
                ha="center", va="bottom", fontsize=8)

        for axis in (axis_text, axis_pipe):
            axis.grid(axis="y", alpha=0.25)
            axis.tick_params(axis="y", labelsize=8)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        self.optimization_figure.subplots_adjust(left=0.08, right=0.98, top=0.86,
                                                 bottom=0.16, wspace=0.22)
        self.optimization_canvas.draw_idle()


def _enable_windows_dpi_awareness():
    """Windows 高分屏下避免字体发虚，其它系统直接跳过。"""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="CLIP_Jittor CIFAR-100 图像分类演示界面")
    parser.add_argument("--weights", type=Path, default=None,
                        help="Jittor 权重文件；不传时若 runs/jittor-full/weights.npz 存在则用它，否则占位演示")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    add_short_text_argument(parser)
    parser.add_argument("--image", type=Path, help="启动后立即预测这张图片")
    parser.add_argument("--optimization-dir", type=Path, default=None,
                        help="优化对照结果目录（含 summary.json）；默认读取 docs/optimization/three_methods_cmp_full")
    parser.add_argument("--demo", action="store_true", help="强制使用占位演示后端")
    args = parser.parse_args(argv)

    _enable_windows_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit("无法启动图形界面：请确认当前环境有可用显示器。") from exc

    weights_text = ""
    if args.weights is not None:
        weights_text = str(args.weights)
    elif not args.demo:
        default_weights = ROOT / "runs/jittor-full/weights.npz"
        if default_weights.is_file():
            weights_text = str(default_weights)

    app = ClipApp(root, weights_path=weights_text, device=args.device, image_path=args.image,
                  short_text=args.short_text, optimization_dir=args.optimization_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
