# CLIP_Jittor · C06

用 Jittor 迁移 CLIP 的零样本图像分类推理流程，与 PyTorch / OpenCLIP 在 CIFAR-100 测试集上逐项对照。使用公开权重，不重新预训练。

**当前进度**　Jittor 双编码器已接通，支持从本地 NPZ 严格加载参数，并用固定样本对照 OpenCLIP。参见 [D 的验证记录与 E 的接入示例](docs/integration.md)。独立图像预处理和全量 Jittor 评估入口待完成。

- **[组员从这里开始：分支、提交与 PR](CONTRIBUTING.md)** · [AI 协作规则](AGENTS.md)
- [接口和联调顺序](docs/workflow.md) · [实验记录与提交清单](docs/records.md)
- [实验配置](configs/vit_b32_cifar100.json) · [Jittor 编译排查](docs/jittor-setup.md)
- [论文](https://proceedings.mlr.press/v139/radford21a.html) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [OpenCLIP 模型配置](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/model_configs/ViT-B-32-quickgelu.json) · [Jittor](https://github.com/Jittor/jittor) · [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)

## 项目架构与分工

| 目录 | 负责人 | 当前职责与交接 |
| --- | --- | --- |
| [baseline_torch/](baseline_torch/) · [configs/](configs/) | A、D | A 定义基线并导出权重、固定输入和全量结果；D 离线重放并导出参考特征 |
| [jittor_clip/](jittor_clip/) | B、C、D | B 写视觉与共享层，C 写文本与分词，D 装配模型并校验权重 |
| [verification/](verification/) | D | 对比固定输入下的特征、逐层输出和 logits，定位首次异常 |
| [evaluation/](evaluation/) | E | 从独立预测统计 Top-1、Top-5、预测一致率，分析分歧样本 |
| [tests/](tests/) | 全员 | 各模块负责人维护测试，跨模块改动同时验证交接双方 |

**D 验模型，E 评任务。** D 用固定张量隔离模型差异；E 从原图与类别名出发调用同一模型，不能把参考特征用于正式分类。详细的[文件归属与开发顺序](docs/workflow.md)区分了现有工具与待实现入口。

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
| [image_encoder.py](jittor_clip/image_encoder.py) | 视觉分支，取 CLS 位置并投影 |
| [tokenizer.py](jittor_clip/tokenizer.py)、[text_encoder.py](jittor_clip/text_encoder.py) | 字节级 BPE、因果掩码、EOT 池化和文本投影 |
| [transformer.py](jittor_clip/transformer.py) | 双塔共用的残差块与 QuickGELU |
| [weights.py](jittor_clip/weights.py)、[model.py](jittor_clip/model.py) | 参数映射与回读，创建双塔模型，归一化、缩放并计算相似度 |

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

**E · 整体对照。** 待 Jittor 独立评估入口生成[相同格式](docs/workflow.md)的结果目录后运行：

```bash
python -m evaluation.compare runs/torch-full runs/jittor-full
```

比较固定输入、特征和 logits，报告 Top-1、Top-5、准确率差值（候选减基线，单位为百分点）及逐样本 Top-1 一致率。工具会拒绝样本顺序、标签、提示词、原始参数摘要或固定输入不一致的结果。未自动判断迁移是否成功，请结合实际精度和分歧样例分析。

本仓库的 MIT 许可证适用于本组代码。论文、数据、第三方代码和权重遵循各自来源的许可。请勿提交课程内部材料、个人信息、数据集、模型权重或原始运行目录。
