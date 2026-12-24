# Jittor 模型接入与固定样本验证

## E 如何用模型生成得分

使用 [Jittor 环境](../README.md) 和 A 导出的 `weights.npz`。将 `CLIP_BPE_PATH` 设为原版 `bpe_simple_vocab_16e6.txt.gz` 文件的路径。仅需本地词表和权重，推理进程无需导入 PyTorch 或 OpenCLIP。

下面的函数在整个评估期间只创建一次模型、计算一次文本特征。调用方传入原始类别列表和一系列已完成独立图像预处理的 FP32 批次，每个批次的形状为 `[B, 3, 224, 224]`。输出按原类别顺序排列。

```python
import json
from pathlib import Path

import jittor as jt

from jittor_clip.model import create_model
from jittor_clip.tokenizer import tokenize


def score_batches(weights_path, classes, image_batches, expected_sha256=None):
    cfg = json.loads(Path("configs/vit_b32_cifar100.json").read_text(encoding="utf-8"))
    model = create_model(model_name=cfg["model"], weights=weights_path,
                         expected_sha256=expected_sha256)
    prompts = [cfg["prompt"].format(class_name=c.replace("_", " ")) for c in classes]
    token_ids = tokenize(prompts)
    with jt.no_grad():
        text = model.encode_text(jt.array(token_ids))
    for images in image_batches:
        with jt.no_grad():
            visual = model.encode_image(jt.array(images))
            logits = model.compute_logits(visual, text).numpy().copy()
        yield logits
```

- `create_model` 支持 `ViT-B-32-quickgelu`，返回已切换到推理模式的模型。提供 `expected_sha256` 后，摘要不匹配会中止加载。省略它时仍计算摘要、检查参数并回读，但不会核对外部摘要。
- `model.load_report["weights_sha256"]` 是原始参数内容的 SHA-256，由 [fingerprint](../verification/weights.py) 在形状转换前计算。E 将该值写入评估记录和预测文件。不要用整个 NPZ 文件的散列替代。
- `encode_image` 与 `encode_text` 分别返回归一化后的 `[B, 512]` 和 `[C, 512]`。`encode_text` 默认按完整 77 位计算，也支持传入可选参数 `short_text="auto"` 或不小于本批有效长度的整数（仅裁去整批共有的尾部补零列，保留 EOT 与因果掩码对齐），详见 [实验记录与提交清单](records.md)。保存固定输入时，使用 E 独立生成的图像、完整 77 位 Token ID、这两份特征和 `model.logit_scale.numpy().reshape(())`。
- `compute_logits` 内部已对原始 `logit_scale` 取一次指数，返回 `[B, C]`。直接保存原始得分，不做 softmax。E 从原图开始做 32 张联调，再评估完整测试集。产物格式见[交接约定](workflow.md)。

## D 如何复核

在仓库根目录按 [README 第 4 节](../README.md#4-结果对照) 操作。使用同一份基线目录和同一采集模式，分别启动 PyTorch 和 Jittor 进程。每次实验使用新的输出目录。

1. [PyTorch 重放](../baseline_torch/export_features.py) 校验摘要后加载源参数，用 A 的固定图文输入重放。归一化特征与 A 的记录对齐后才写入参考检查点。
2. [Jittor 回归](../jittor_clip/verify.py) 检查预测和元数据的摘要，用原版词表重新编码 A 的提示词，逐项核对 Token ID。模型使用固定图像张量和重新生成的 ID。任何输入不匹配都会停止验证。
3. [严格加载器](../jittor_clip/weights.py) 在写入前核对源摘要、映射唯一性、键集合、形状、FP32 类型与有限值。所有参数写入后，再从模型逐项回读。加载清单保存在 `parameters.json`。
4. 采集残差块输出及未归一化的投影。验证目录保存 `intermediate.npz`、`golden.npz`、`logits.npy` 和 `report.json`。报告列出各项形状、最大与平均绝对误差、逐元素超限数及 Top-1 分歧样本编号。

| 原始键 | 模型键 | 数量 | 形状处理 |
| --- | --- | ---: | --- |
| `visual.*` | `image_encoder.*` | 152 | 保持原形状 |
| 无前缀的文本参数 | `text_encoder.*` | 149 | 保持原形状，投影矩阵直接右乘 |
| `logit_scale` | `logit_scale` | 1 | 允许标量 `()` 转为 `(1,)` |

### 2026-12-21 固定输入记录

本次使用基于 `14a773e` 的 D 本地集成代码，Linux x86-64、Python 3.11.18、NumPy 1.26.4、CPU FP32。参考端为 PyTorch 2.6.0+cpu 和 OpenCLIP 3.2.0。Jittor 1.3.11.0 端按[编译记录](jittor-setup.md)使用 GCC 15、补充头文件及虚拟环境内的 StackVector 修正，关闭 MKL 和 CUDA。

从仓库根目录运行以下命令可复现这次固定样本对照。假设已完成两个环境的安装和本机编译配置。再次运行时更换 `RUN`。

```bash
export CLIP_BPE_PATH="$PWD/.venv-torch/lib/python3.11/site-packages/open_clip/bpe_simple_vocab_16e6.txt.gz"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
RUN=runs/d-integration
.venv-jittor/bin/python check_full.py full_local
.venv-torch/bin/python -m baseline_torch.export_features full_local --output-dir "$RUN/reference"
.venv-jittor/bin/python -m jittor_clip.verify full_local --reference-dir "$RUN/reference" --output "$RUN/jittor"
```

`check_full.py` 仅复核 A 已有的实验文件，使用该次导出的固定摘要和统计结果。更换基线时应按新实验记录核对。两套环境分别执行 `python -m unittest discover -s tests -v`。Jittor 通过 47 项，跳过 2 项 OpenCLIP 测试。PyTorch 通过 20 项，跳过 29 项 Jittor 测试。两边合计覆盖 49 个不同的测试，无失败。

输入来自 A 的 CIFAR-100 test 基线。样本 ID 为 0–7，使用基线已预处理的固定图像。100 条提示词沿用配置的单模板和原始类别顺序。源摘要为 `083a718789dc8527f10651077d17813a35ae081deb82eedecbf7ed58fa2f788e`。302 个参数回读一致，7,700 个 Token ID 逐项相同。

采用逐元素判据 `abs(Jittor - 参考值) <= atol + rtol × abs(参考值)`。各层及特征沿用基线重放的 FP32 容差，`atol = rtol = 1e-4`。本次权重的相似度缩放倍数为 100，logits 沿用前次审核的 `atol = 1e-3`、`rtol = 1e-4`。即使分数误差在限值内，出现 Top-1 分歧也会使回归失败。

| 检查点 | 形状 | 最大绝对误差 | 平均绝对误差 | 超限元素 |
| --- | --- | ---: | ---: | ---: |
| visual.block.00 | 8 × 50 × 768 | 8.82149e-6 | 3.61714e-7 | 0 |
| visual.block.11 | 8 × 50 × 768 | 7.91550e-5 | 2.66695e-6 | 0 |
| visual.proj | 8 × 512 | 1.66297e-5 | 1.25819e-6 | 0 |
| text.block.00 | 100 × 77 × 512 | 1.22070e-4 | 7.58374e-8 | 0 |
| text.block.11 | 100 × 77 × 512 | 1.22070e-4 | 5.99825e-7 | 0 |
| text.proj | 100 × 512 | 1.09673e-5 | 3.55971e-7 | 0 |
| image_features | 8 × 512 | 1.31130e-6 | 1.07535e-7 | 0 |
| text_features | 100 × 512 | 7.15256e-7 | 3.83087e-8 | 0 |
| logits | 8 × 100 | 6.10352e-5 | 1.16396e-5 | 0 |

8 张图的 Top-1 与基线全部一致。另用 `RUN=runs/d-layers`，在两条特征命令上同时加 `--all-layers`，验证两端各 12 个残差块、2 个投影、2 个归一化特征及 logits。29 项均无超限，两种模式的 800 个得分逐项相同。本次固定输入回归未覆盖独立图像预处理、全量 Jittor 准确率或 GPU 执行；后续 E 已在 [jittor_clip/run.py](../jittor_clip/run.py) 与 [evaluation/data.py](../evaluation/data.py) 中接入上述模型与独立预处理并完成 CIFAR-100 全量评估，结果见 [实验记录与提交清单](records.md)。

若对照失败，先核对源摘要、样本顺序与分词结果。输入一致时，两端都加 `--all-layers`，从各塔第 00 块开始寻找首次超限位置。两端投影均正常时，再查 L2 归一化、缩放和矩阵乘法。
