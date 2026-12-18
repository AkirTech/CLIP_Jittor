# CLIP_Jittor · C06

用 Jittor 迁移 CLIP 的零样本图像分类推理流程，与 PyTorch / OpenCLIP 在 CIFAR-100 测试集上逐项对照。使用公开权重，不重新预训练。

**当前状态：初始化。** 已有基线运行与导出脚本、NumPy 评估工具、Jittor 双编码器装配和部分算子。尚未完成两个编码器、参数映射及独立 Jittor 评估入口。离线测试使用随机权重或合成张量，不代表预训练模型准确率。

- **[组员从这里开始：分支、提交与 PR](CONTRIBUTING.md)** · [AI 协作规则](AGENTS.md)
- [接口和联调顺序](docs/workflow.md) · [实验记录与提交清单](docs/records.md)
- [实验配置](configs/vit_b32_cifar100.json) · [Jittor 编译排查](docs/jittor-setup.md)
- [论文](https://proceedings.mlr.press/v139/radford21a.html) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [OpenCLIP 模型配置](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/model_configs/ViT-B-32-quickgelu.json) · [Jittor](https://github.com/Jittor/jittor) · [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)

## 1. 本地检查

从仓库根目录执行。推荐 Linux、Python 3.11，两个框架分别建环境。只需检查共享指标时，安装 NumPy 后运行：

```bash
python -m unittest discover -s tests -p 'test_evaluation.py' -v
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
python -m unittest discover -s tests -v
```

首次导入需要 C++ 编译器和 Python 开发头文件。若遇到找不到 python-config 或 GCC 编译失败，见[排查记录](docs/jittor-setup.md)。测试按环境跳过未安装的框架，请确认本环境对应的测试没有被跳过。

图像和文本同学各自维护独立的文件与测试，不需要同时修改装配入口：

| 文件 | 职责 |
| --- | --- |
| [image_encoder.py](jittor_clip/image_encoder.py) | 视觉分支，已有图块展开、CLS 与位置编码拼装 |
| [text_encoder.py](jittor_clip/text_encoder.py) | 文本分支，已有因果掩码 |
| [transformer.py](jittor_clip/transformer.py) | 共享算子，已有 QuickGELU |
| [model.py](jittor_clip/model.py) | 注入两个编码器，归一化、缩放并计算相似度 |

## 4. 结果对照

待 Jittor 生成[相同格式](docs/workflow.md)的结果目录后运行：

```bash
python -m evaluation.compare runs/torch-full runs/jittor-full
```

比较固定输入、特征和 logits，报告 Top-1、Top-5、准确率差值（候选减基线，单位为百分点）及逐样本 Top-1 一致率。工具会拒绝样本顺序、标签、提示词、原始参数摘要或固定输入不一致的结果。未自动判断迁移是否成功，请结合实际精度和分歧样例分析。

本仓库的 MIT 许可证适用于本组代码。论文、数据、第三方代码和权重遵循各自来源的许可。请勿提交课程内部材料、个人信息、数据集、模型权重或原始运行目录。
