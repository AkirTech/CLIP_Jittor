# 五人协作与接口约定

这是一份任务计划，不代表已完成的个人贡献。初始化代码是公共起点；最终按实际提交、实验与讲解填写分工说明。

| 负责人 | 分支建议 | 编码与验收 | 汇报、材料 |
| --- | --- | --- | --- |
| A · 基线与数据 | `feat/baseline` | `baseline_torch/`、`configs/`；跑通 32 张和全量，导出固定样本与原始参数；补齐不依赖 torchvision 的数据读取和图像预处理 | 任务、预处理、原代码复现记录 |
| B · 图像 | `feat/vision` | `jittor_clip/image_encoder.py`、`tests/test_image_encoder.py`；完成图像编码、对照 CLS 与投影；主维护共享 Transformer | ViT、注意力与视觉特征误差 |
| C · 文本 | `feat/text` | `jittor_clip/text_encoder.py`、`tests/test_text_encoder.py`；完成独立分词、因果注意力、EOT 池化和投影；评审共享层 | 提示词、掩码与文本特征误差 |
| D · 集成与权重 | `feat/weights` | `jittor_clip/model.py`、新增 `weights.py`；逐键检查参数，保存逐层误差及异常键清单 | 权重转换、框架迁移运行记录 |
| E · 评估与分析 | `feat/eval` | `evaluation/`、新增 `jittor_clip/run.py`；接入两端结果，核对逐样本预测、分歧样例及可选改进 | 对照表、局限、演示整合 |

## 先约定边界，再并行

- 图像端：`ImageEncoder.execute(images)`，FP32 输入 `[B,3,224,224]`，返回 `[B,512]`。图块大小 32，49 个 patch 加 1 个 CLS。视觉分支无因果掩码。
- 文本端：`TextEncoder.execute(token_ids)`，整数输入 `[C,77]`，返回 `[C,512]`。先定位结束标记再投影，不取最后一个 padding。类别名下划线换空格，不改变索引。
- 两端都返回**已投影、未归一化**的特征。D 在 `CLIP(image_encoder, text_encoder, logit_scale)` 中统一做 L2 归一化及温度缩放。传入原始对数尺度，不要提前取指数。
- 共享代码放在 `jittor_clip/transformer.py`。B 和 C 先约定 `Transformer(width, layers, heads)` 与 `execute(x, mask=None)`，输入输出均为 `[batch, length, width]`，加性 mask 为 `[length,length]`。B 单独发共享层 PR，C 评审；图像和文本分别实例化，**不共享权重**。
- 若某一端逐渐发展出多个独立模型或分词、预处理等模块，再考虑拆子包。现在不建两套 Transformer。

## 联调顺序

1. A 提供 32 张的小实验与参数，D 检查来源摘要，B/C 用同一批输入开发。不要将运行产物提交到公开仓库。
2. B/C 分别验证预处理或分词、首个残差块、最终投影。D 先核对参数名称、形状、QKV 顺序和转置规则，缺键或多键要报告，不能静默跳过。
3. E 先对照固定输入，再用从原始图像和类别名开始的独立 Jittor 流程评估。正式运行不能依赖 PyTorch、torchvision、OpenCLIP 或预先计算的 PyTorch 特征。
4. 全量对照完成后才做多模板等选做实验。保留单模板 Jittor 结果，单独报告改进效果，不混入框架对照。

## 运行产物契约

每次运行单独建目录。使用 NumPy 数组，不存 Python 对象；读取时不启用 pickle。

| 文件 | 必需内容 |
| --- | --- |
| `golden.npz` | 首 G 张预处理后的 `images`、全部类别 `token_ids`、归一化的 `image_features[G,512]` 和 `text_features[C,512]`、原始 `logit_scale`。默认 G=8，样本不足时取全部。 |
| `predictions.npz` | 测试集原始索引 `sample_ids[N]`、整数 `labels[N]`、字符串 `prompts[C]`、原始 `weights_sha256`、缩放后且未经 softmax 的 `logits[N,C]`。前 G 行对应固定输入。 |
| `metrics.json` | 记录框架、设备、精度、配置、样本量和准确率，便于归档。 |
| `weights.npz` | 仅基线按需导出。键为原始 state_dict 键。D 在映射前按 `baseline_torch/run.py` 的 fingerprint 算法核验，保留源参数摘要；映射后另查逐层误差。 |

## Git 约定

每人从最新 main 新建分支，示例：

```bash
git switch main
git pull --ff-only
git switch -c feat/vision
# 完成一个可验证的改动后
python -m unittest discover -s tests -p 'test_image_encoder.py' -v
git add jittor_clip/image_encoder.py tests/test_image_encoder.py
git commit -m "feat(vision): implement patch embedding"
git push -u origin feat/vision
```

在 GitHub 发 PR，写明改动、测试命令和输出摘要，由另一人审阅。共享接口变化先通知下游。报告和 PPT 每人提供自己模块的图、实验依据与答疑要点。
