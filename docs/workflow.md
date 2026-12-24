# 接口与联调约定

分支和 Git 操作见[组员指南](../CONTRIBUTING.md)。固定配置：ViT-B/32 QuickGELU、OpenAI 权重、FP32、CIFAR-100 test。以下为模块接口与交接约定，全部核心模块及独立评估流水线均已合入 `main`。

## D 和 E 的分界

| | D · 架构、模型集成与数值验证 | E · 下游评估与改进 |
| --- | --- | --- |
| 要回答 | 相同张量输入时，两个模型从哪里开始产生差异？ | 独立处理相同原始样本时，分类结果差多少？ |
| 起点 | A 的源权重、固定图像张量与全部 Token ID | CIFAR-100 原图、原始类别顺序、统一提示词、D 装配的模型 |
| 范围 | 默认 8 张图、100 段文本，检查参数、两端首末层、投影和 logits | 先跑 32 张联调，再评估完整测试集，保留每个样本的预测 |
| 交付 | 可调用模型、权重加载清单、关键点误差表、异常定位与回归测试 | Top-1/5、差值（百分点）、预测一致率、分歧样例和图表 |
| 不负责 | 不重复实现全量数据循环、分类指标和改进实验 | 不重写权重映射、不采集网络内部各层、不用参考特征做分类 |

**两人都看 logits，但目的不同。** D 比较前 G 行的数值误差；E 比较全量排名和任务表现。E 的汇总命令调用 D 的固定样本检查，不要求 E 导出全量中间层。全量准确率接近不代表逐层验证通过。

## 模块归属与接口

D 已完成目录划分、模块边界、接口和协作流程设计。后续 D 维护跨模块契约；各分支负责人交付本模块测试，不把全部排错任务集中给 D。

### A、B、C → D

- **A** 维护 `configs/`、`baseline_torch/run.py`、`prepare_weights.py`、`check_full.py`，负责基线环境复现、本地权重转换与基线产物核验。A 只导出源参数，不做 Jittor 参数映射；独立图像预处理（NumPy + Pillow，按测试集原序 Bicubic 缩放到 224×224 与 CLIP 归一化）由 E 在 `evaluation/data.py` 实现并与 A 基线 `golden.npz` 逐元素对齐。
- **B** 维护 `jittor_clip/image_encoder.py`。`ImageEncoder.execute(images)` 接收 FP32 `[B,3,224,224]`，将 49 个 patch 加 1 个 CLS，无因果掩码，输出 `[B,512]`。
- **C** 维护 `jittor_clip/text_encoder.py` 和 `jittor_clip/tokenizer.py`。`TextEncoder.execute(token_ids)` 接收整数 `[C,77]`，使用因果掩码，取 EOT 位置，输出 `[C,512]`。
- **B 实现、C 评审** `jittor_clip/transformer.py`。`Transformer(width, layers, heads)` 的 `execute(x, mask=None)` 输入输出为 `[batch,length,width]`，加性 mask 为 `[length,length]`。图像和文本复用代码，不共享参数。

### D → E

两端编码器返回投影。D 在 `jittor_clip/model.py` 的 `CLIP` 统一做 L2 归一化，对原始 `logit_scale` 只取一次指数。E 通过以下接口计算得分，完整示例见[接入与验证记录](integration.md)。

```python
from jittor_clip.model import create_model

model = create_model(model_name=cfg["model"], weights=weights_path)
model.eval()
text_features = model.encode_text(token_ids)  # [C,512]，同一套提示词只计算一次；可选 short_text="auto" 或指定长度加速
image_features = model.encode_image(images)   # [B,512]，每批计算
logits = model.compute_logits(image_features, text_features)  # [B,C]，未做 softmax
```

| 负责人 | 模块 | 用途与进度 |
| --- | --- | --- |
| D | `jittor_clip/model.py`、`jittor_clip/weights.py`、`verification/weights.py` | 创建模型、计算源摘要、严格映射、加载与回读 |
| D | `baseline_torch/export_features.py`、`jittor_clip/verify.py`、`verification/` | 在各自框架中采集检查点，用 NumPy 对照固定样本 |
| E | `jittor_clip/run.py`、`evaluation/data.py`、`evaluation/metrics.py`、`evaluation/report.py`、`evaluation/compare.py`、`evaluation/optimization_report.py`、`evaluation/predict_gui.py` | 已完成原序预处理、独立推理落盘（含 `--short-text` 记录）、全量指标对照、优化对比汇总及 4 页 Tkinter 演示界面 |

D 的 PyTorch 采集脚本仅在基线环境运行。D 的摘要和对照工具只用 NumPy，不能从基线脚本导入框架依赖。E 的正式推理只调用 A、C 的独立输入处理与 D 的模型，不依赖 PyTorch、torchvision 或 OpenCLIP。

## 联调与验收顺序

1. **A 先交基线。** 按 [README](../README.md) 跑 32 张并导出权重。B/C 对齐图像张量和 Token ID；D 可先做参考层采集；E 用合成数据测试指标。产物私下共享。
2. **D 装配并检查。** 以 NPZ 为主，先对原始参数计算 `verification.weights.fingerprint`，再做名称映射。当前配置预期 302 个源条目。逐项检查缺失、多余、重复映射、形状、有限值与写入值。只对 `logit_scale` 显式允许标量 `() → (1,)`。不静默跳过错误；PTH 对照为选做。
3. **D 固定输入回归。** B、C 用同一批张量和源权重分别导出本端检查点，D 汇总对照并验证最终 logits。记录误差与容差依据；若超限，再用全层模式定位。交 E 模型提交号、源摘要、加载清单和误差表，不把“脚本跑完”当成通过。
4. **E 独立评估。** 从原始样本重新生成输入与预测，先对照 32 张，再对照全量。按原始类别顺序将名称中的下划线换为空格，使用配置里的单模板。改进实验另存目录，以未改进的 Jittor 版本为对照。
5. **差异回查。** 顺序、提示词、划分不一致由 E 与 A 先查；预处理或分词不同分别找 A、C。输入相同但预测不同时，E 给 D 样本 ID、两端分数、版本及摘要。D 定位偏差，B/C/D 按模块修复，D 回归后 E 重跑受影响实验。

## 什么时候停止排查？

主线是同权重、同输入、相同位置的关键输出及全量指标对照。若关键点与 logits 均在事先约定的容差内，且没有未解释的预测差异，就记录结果，不必遍历所有层。格式跑分、每层绘图、同时实现多种误差指标和独立总控工具都不是交付前提。

## 文件约定

每次实验单独建目录。NPZ 仅存数值或字符串数组，读取不用 pickle。N 为本次样本数，C 为类别数，G 为固定样本数（默认 8，不超过 N）。

| 文件 | 生成者与内容 |
| --- | --- |
| `weights.npz` | A 按需导出。键为原始 state_dict 键；D 校验的源摘要须与基线一致。 |
| `golden.npz` | A、E 各自生成：前 G 张 `images`、全部 `token_ids`、归一化 `image_features[G,512]`、`text_features[C,512]` 和原始 `logit_scale`。只在对照阶段比较两份结果。 |
| `predictions.npz` | A、E 各自生成：`sample_ids[N]`、`labels[N]`、`prompts[C]`、`weights_sha256`、`logits[N,C]`。前 G 行与固定样本对应。 |
| `metrics.json` | A、E 各自记录框架、设备、精度、配置、样本量、源摘要和准确率。 |
| `intermediate.npz` | D 用 [PyTorch 导出脚本](../baseline_torch/export_features.py) 和 [Jittor 校验脚本](../jittor_clip/verify.py) 分别采集。默认每端只取 00、11 和 proj，排错用 `intermediate-all.npz`。`visual.block.00` 至 `visual.block.11`、`text.block.00` 至 `text.block.11` 均取残差块输出。`visual.proj`、`text.proj` 取归一化前的投影输出。 |

按 [README](../README.md) 运行固定样本回归。两端选择相同的采集模式。D 的验证目录另存固定输入的 `golden.npz`、`logits.npy`、加载清单 `parameters.json` 和容差判定 `report.json`。这些文件只供验证，E 应从原图和原始类别独立生成完整评估目录。单独运行 `verification.compare_layers` 只检查名称、形状、有限值及绝对误差。
