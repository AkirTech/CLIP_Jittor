# CLIP_Jittor · C06

用 Jittor 迁移 CLIP 的零样本图像分类推理流程，与 PyTorch / OpenCLIP 在 CIFAR-100 测试集上逐项对照。使用公开权重，不重新预训练。

**当前进度**　端到端 Jittor 迁移、逐层固定样本回归、CIFAR-100 全量独立评估、短提示词文本编码加速优化及 Tkinter 交互演示均已合入 `main`。全量 10,000 张测试图上，Jittor 与 OpenCLIP 基线的 Top-1 均为 `64.48%`、Top-5 均为 `88.40%`，逐样本 Top-1 预测一致率 `100.00%`；短提示词裁剪/去 PAD 优化在零精度损失下实现文本编码 **7.38×–7.97×**（Jittor 实测 **7.56×**）加速。详见 [D 的验证记录](docs/integration.md)、[实验记录与提交清单](docs/records.md) 与 [优化实验对照总表](docs/optimization/three_methods_cmp_full/CLIP优化实验对照总表.md)。

- **[组员从这里开始：分支、提交与 PR](CONTRIBUTING.md)** · [AI 协作规则](AGENTS.md)
- [接口和联调顺序](docs/workflow.md) · [实验记录与提交清单](docs/records.md) · [优化实验对照总表](docs/optimization/three_methods_cmp_full/CLIP优化实验对照总表.md)
- [实验配置](configs/vit_b32_cifar100.json) · [Jittor 编译排查](docs/jittor-setup.md)
- [论文](https://proceedings.mlr.press/v139/radford21a.html) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [OpenCLIP 模型配置](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/model_configs/ViT-B-32-quickgelu.json) · [Jittor](https://github.com/Jittor/jittor) · [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)

## 项目架构与分工

| 目录 | 负责人 | 当前职责与交接 |
| --- | --- | --- |
| [baseline_torch/](baseline_torch/) · [configs/](configs/) | A、D | A 定义基线并导出权重、固定输入和全量结果，附 [prepare_weights.py](prepare_weights.py) 与 [check_full.py](check_full.py)；D 离线重放并导出参考特征 |
| [jittor_clip/](jittor_clip/) | B、C、D、E | B 写视觉与共享层，C 写文本与分词，D 装配模型、校验权重与回归，E 写独立评估入口 [run.py](jittor_clip/run.py) |
| [verification/](verification/) | D | 对比固定输入下的特征、逐层输出和 logits，定位首次异常 |
| [evaluation/](evaluation/) | E | 独立图像预处理、产物落盘、全量 Top-1/5 与一致率对照、优化对比数据整理（[optimization_report.py](evaluation/optimization_report.py)）及演示界面 [predict_gui.py](evaluation/predict_gui.py) |
| [tests/](tests/) | 全员 | 各模块负责人维护测试，跨模块改动同时验证交接双方 |

**D 验模型，E 评任务。** D 用固定张量隔离模型差异；E 从原图与类别名出发调用同一模型，不把参考特征用于正式分类。各模块边界、接口与产物格式见 [接口与联调约定](docs/workflow.md)。

## 1. 本地检查

从仓库根目录执行。推荐 Linux、Python 3.11，两个框架分别建环境。只需检查共享指标时，安装 NumPy 后运行：

```bash
python -m unittest discover -s tests -p 'test_consistency.py' -v  # D
python -m unittest discover -s tests -p 'test_evaluation.py' -v   # E
```

## 2. PyTorch 基线

```bash
python3.11 -m venv .venv-torch
source .venv-torch/bin/activate
# Linux CPU 示例；使用 CUDA 时请先装与本机匹配的同版本 torch 和 torchvision。
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-torch.txt
python -m unittest discover -s tests -v

# 首次使用会下载公开权重；--download 仅控制 CIFAR-100 下载。
python -m baseline_torch.run --download --limit 32 --export-weights --output runs/torch-smoke
# 不加 --limit 才会评估整个测试集。默认 CPU，可添加 --device cuda。
python -m baseline_torch.run --output runs/torch-full
deactivate
```

使用 ViT-B/32（QuickGELU）、OpenAI 权重、FP32。采用 OpenCLIP 验证预处理，按数据集原始类别顺序生成单模板提示词。不同实验必须用不同输出目录。模型参数仅在指定 `--export-weights` 时保存。

若离线复用本地原始权重 `weights/ViT-B-32.pt`，可先运行 `python prepare_weights.py` 校验 SHA-256 并转为 `weights/openai.safetensors`，再以 `--config configs/vit_b32_local.json` 启动基线评估；已有全量基线目录可用 `python check_full.py <基线目录>` 核验文件完整性与指标复算。

## 3. Jittor 端

```bash
python3.11 -m venv .venv-jittor
source .venv-jittor/bin/activate
python -m pip install -r requirements-jittor.txt
# 若已按第 2 步安装 OpenCLIP，可只复用它随包提供的 BPE 词表文件。
export CLIP_BPE_PATH="$PWD/.venv-torch/lib/python3.11/site-packages/open_clip/bpe_simple_vocab_16e6.txt.gz"
python -m unittest discover -s tests -v
```

首次导入需要 C++ 编译器和 Python 开发头文件。若遇到找不到 python-config 或 GCC 编译失败，见[排查记录](docs/jittor-setup.md)。测试按环境跳过未安装的框架，请确认本环境对应的测试没有被跳过。

也可将 `CLIP_BPE_PATH` 指向单独提供的原版词表。仅运行合成数据单测时可不设置，此时会跳过原版词表测试。Jittor 推理环境无需安装 PyTorch 或 OpenCLIP。

| 文件 | 职责 |
| --- | --- |
| [image_encoder.py](jittor_clip/image_encoder.py) | 视觉分支，卷积切块、前置 CLS 并投影 |
| [tokenizer.py](jittor_clip/tokenizer.py)、[text_encoder.py](jittor_clip/text_encoder.py) | 字节级 BPE、因果掩码、EOT 池化、文本投影与可选短提示词裁剪加速（`short_text`） |
| [transformer.py](jittor_clip/transformer.py) | 双塔共用的 pre-LN 残差块与 QuickGELU |
| [weights.py](jittor_clip/weights.py)、[model.py](jittor_clip/model.py) | 参数摘要校验、严格映射与回读，双塔装配、L2 归一化与相似度计算 |
| [verify.py](jittor_clip/verify.py) | 固定输入逐层回归，生成 `parameters.json`、`intermediate.npz` 与 `report.json` |
| [run.py](jittor_clip/run.py) | 独立零样本评估入口（支持 `--short-text`），配合 [data.py](evaluation/data.py) 与 [report.py](evaluation/report.py) 生成全量产物 |
| [optimization_report.py](evaluation/optimization_report.py)、[predict_gui.py](evaluation/predict_gui.py) | 优化对比汇总与 Tkinter 演示界面（单图推理与输入显著性热力图、数据可视化、结果对照、优化对比；需 `matplotlib` 与 `tkinter`） |

**Jittor 独立评估与演示。** 以下命令仅在 `.venv-jittor` 环境下运行，无需 PyTorch 或 OpenCLIP（`Pillow` 随 Jittor 自动安装）：

```bash
# 32 张联调冒烟
python -m jittor_clip.run --data data --weights runs/torch-smoke/weights.npz --limit 32 --output runs/jittor-smoke
# CIFAR-100 test 全量 10,000 张评估（默认完整 77 位文本；可用 --device cuda）
python -m jittor_clip.run --data data --weights runs/torch-full/weights.npz --output runs/jittor-full
# 可选改进：启用短提示词公共尾部补零裁剪（--short-text 自动选长，或 --short-text 10 指定长度）
python -m jittor_clip.run --data data --weights runs/torch-full/weights.npz --short-text --output runs/jittor-short
# 可选：启动交互演示界面（支持 --short-text 与 --optimization-dir；未传权重时进入占位演示模式）
python -m evaluation.predict_gui --weights runs/torch-full/weights.npz --short-text
```

## 4. 结果对照

**D · 固定样本回归。** 从仓库根目录运行。下例使用第 2 步生成的基线目录，也可将 `BASE` 设为已收到的 `full_local`。两个命令分别使用各自的解释器，输出写入新目录，保留基线原件。

```bash
BASE=runs/torch-smoke
RUN=runs/d-check
.venv-torch/bin/python -m baseline_torch.export_features "$BASE" --output-dir "$RUN/reference"
.venv-jittor/bin/python -m jittor_clip.verify "$BASE" --reference-dir "$RUN/reference" --output "$RUN/jittor"
```

默认对照 6 个中间检查点、归一化特征及固定行 logits。查看 `$RUN/jittor/parameters.json` 和 `$RUN/jittor/report.json`。任一元素超限或 Top-1 不一致时，命令保留报告并以非零状态退出。若需定位，换用新的 `RUN`，两个命令都加 `--all-layers`，对照全部 26 个中间检查点。

**D · 单独复查中间层。** 下面的命令只需 NumPy，按名称报告最大和平均绝对误差。

```bash
python -m verification.compare_layers "$RUN/reference/intermediate.npz" "$RUN/jittor/intermediate.npz"
```

**E · 整体对照。** 运行 `jittor_clip.run` 生成与基线[相同格式](docs/workflow.md)的结果目录后，使用 NumPy 执行跨框架对照：

```bash
python -m evaluation.compare runs/torch-full runs/jittor-full
```

比较固定输入、特征和 logits，报告 Top-1、Top-5、准确率差值（候选减基线，单位为百分点）及逐样本 Top-1 一致率。工具会拒绝样本顺序、标签、提示词、原始参数摘要或固定输入不一致的结果。实测全量结果（Top-1 `64.48%`、Top-5 `88.40%`、一致率 `100.00%`、logits 最大绝对误差 `6.10e-05`）记录在 [实验记录与提交清单](docs/records.md)。

本仓库的 MIT 许可证适用于本组代码。论文、数据、第三方代码和权重遵循各自来源的许可。请勿提交课程内部材料、个人信息、数据集、模型权重或原始运行目录。
