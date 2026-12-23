"""E：CIFAR-100 测试集的原序读取与 OpenCLIP 图像预处理。

Jittor 端不能引入 torch / torchvision，因此这里用 NumPy 和 Pillow 复现 A 基线用的
预处理口径：Bicubic 缩放到 224x224，再按 CLIP 的均值方差归一化，输出 FP32 NCHW。
类别顺序和样本顺序都保持数据集原序，不做划分、排序或跳采样。
"""

import pickle
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
SOURCE_SIZE = 32
# OpenCLIP ViT-B/32（openai）的归一化参数，必须与 A 的基线一致，否则差值不是迁移误差。
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
_BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")


def _decode_names(names):
    """meta 里的类别名在 py3 下读出来是 bytes，统一转成 str。"""
    return [name.decode("ascii") if isinstance(name, bytes) else str(name) for name in names]


def preprocess_image(image):
    """任意尺寸的 PIL 图像 -> [3, 224, 224] 的 CLIP 输入（FP32，RGB 顺序）。

    与 preprocess()、A 的 torchvision 预处理共用同一口径：先转 RGB，再 Bicubic
    缩放到 224x224，除以 255 后按 CLIP 均值方差归一化。GUI 实时预测直接调用它。
    """
    if not isinstance(image, Image.Image):
        raise TypeError("preprocess_image 需要 PIL.Image.Image")
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), _BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (pixels - CLIP_MEAN) / CLIP_STD


def preprocess(rows):
    """[N, 3072] 的原始像素 -> [N, 3, 224, 224] 的 CLIP 输入。

    CIFAR 每行前 1024 字节是 R，接着是 G，最后是 B，先重塑成 [N, 3, 32, 32]，
    再转成 HWC 才能交给 Pillow 做双三次缩放。
    """
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.ndim != 2 or rows.shape[1] != 3 * SOURCE_SIZE * SOURCE_SIZE:
        raise ValueError("CIFAR-100 图像应为 [N, 3072] 的 uint8 数组")
    batch = rows.reshape(len(rows), 3, SOURCE_SIZE, SOURCE_SIZE).transpose(0, 2, 3, 1)
    out = np.empty((len(batch), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for i, image in enumerate(batch):
        # fromarray 不带 mode，由数组形状推断 RGB，避免 Pillow 高版本的弃用警告。
        out[i] = preprocess_image(Image.fromarray(np.ascontiguousarray(image)))
    return out


class CIFAR100Test:
    """只读的 CIFAR-100 测试集；行序、标签和类别名都保持数据集原序。"""

    def __init__(self, data, labels, classes):
        data = np.asarray(data, dtype=np.uint8)
        labels = np.asarray(labels, dtype=np.int64)
        if data.ndim != 2 or data.shape[1] != 3 * SOURCE_SIZE * SOURCE_SIZE:
            raise ValueError("CIFAR-100 图像应为 [N, 3072] 的 uint8 数组")
        if labels.shape != (len(data),):
            raise ValueError("标签数量与图像数量不一致")
        if len(classes) == 0:
            raise ValueError("类别名列表不能为空")
        if len(labels) and (labels.min() < 0 or labels.max() >= len(classes)):
            raise ValueError("标签越界，类别名与标签不匹配")
        self.data = data
        self.labels = labels
        self.classes = list(classes)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.images(index, index + 1)[0], int(self.labels[index])

    def images(self, start, stop):
        """按原序取 [start, stop) 区间的图像，返回 [B, 3, 224, 224] 的 FP32 张量。"""
        if not 0 <= start < stop <= len(self):
            raise ValueError(f"切片应在 0 到 {len(self)} 之间")
        return preprocess(self.data[start:stop])


def build_prompts(classes, template):
    """按原类别顺序生成提示词；下划线只在提示词里换成空格，类别名本身不改。"""
    if "{class_name}" not in template:
        raise ValueError("提示词模板必须包含 {class_name} 占位符")
    return [template.format(class_name=name.replace("_", " ")) for name in classes]


def load_cifar100_test(root):
    """读取与 torchvision 相同的一份 cifar-100-python（test 与 meta），不重排、不划分。"""
    root = Path(root)
    folder = root / "cifar-100-python" if (root / "cifar-100-python").is_dir() else root
    test_path, meta_path = folder / "test", folder / "meta"
    for path in (test_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path}；请把 cifar-100-python 解压到 {root}")
    # 数据集自带的 pickle 只能按原始格式读，py3 需要用 latin1 解码键名。
    with test_path.open("rb") as handle:
        test = pickle.load(handle, encoding="latin1")
    with meta_path.open("rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    return CIFAR100Test(test["data"], test["fine_labels"], _decode_names(meta["fine_label_names"]))
