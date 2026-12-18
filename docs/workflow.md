# 接口与联调约定

分支、职责和 Git 操作见[组员协作指南](../CONTRIBUTING.md)。以下是计划接口，不表示模型已实现。

## 编码器接口

- 图像端：`ImageEncoder.execute(images)`，FP32 输入 `[B,3,224,224]`，返回 `[B,512]`。图块大小 32，49 个 patch 加 1 个 CLS。视觉分支无因果掩码。
- 文本端：`TextEncoder.execute(token_ids)`，整数输入 `[C,77]`，返回 `[C,512]`。先定位结束标记再投影，不取最后一个 padding。类别名下划线换空格，不改变索引。
- 两端都返回**已投影、未归一化**的特征。D 在 `CLIP(image_encoder, text_encoder, logit_scale)` 中统一做 L2 归一化及温度缩放。传入原始对数尺度，不要提前取指数。
- 共享代码放在 `jittor_clip/transformer.py`。B 实现、C 评审： `Transformer(width, layers, heads)` 与 `execute(x, mask=None)`，输入输出均为 `[batch, length, width]`，加性 mask 为 `[length,length]`。图像和文本分别实例化，**不共享权重**。

## 交接与联调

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
