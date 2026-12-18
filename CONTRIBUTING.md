# 组员协作指南

**只在自己的分支开发，向 `main` 发 PR，另一人看过后再合并。** 五个分支已建好，不用自己新建。第一次推送前，先接受仓库协作者邀请，用自己的 GitHub 账号操作。

## 1. 找到自己的分支

| 成员 | 分支 | 主要文件 | 第一件事 |
| --- | --- | --- | --- |
| A · 基线 | `feat/baseline` | `baseline_torch/`、`configs/` | 跑 32 张，私下共享固定样本、原始权重和摘要 |
| B · 图像 | `feat/vision` | `image_encoder.py`、`transformer.py` | 先把共享 Transformer 单独发 PR，请 C 评审 |
| C · 文本 | `feat/text` | `text_encoder.py`、分词器 | 对齐 token ID 和因果掩码，再接共享层 |
| D · 权重 | `feat/weights` | `model.py`、新增 `weights.py` | 核对权重键名和形状，列出缺失项 |
| E · 评估 | `feat/eval` | `evaluation/`、新增 `jittor_clip/run.py` | 验证指标，再接两端输出做对照 |

表中未写路径的模型文件都在 `jittor_clip/`。每人维护对应测试。改公共接口前先和使用它的人确认，具体尺寸见[接口与联调约定](docs/workflow.md)。

## 2. 第一次：克隆并切换

以下以 **B** 为例。其他人把 `feat/vision` 换成自己的分支。

```bash
git clone https://github.com/AkirTech/CLIP_Jittor.git
cd CLIP_Jittor
git fetch origin
git switch --track origin/feat/vision
git status -sb
```

已克隆就从仓库目录执行 `git fetch origin` 开始的命令。若本地已有该分支，用 `git switch feat/vision`。看到 `feat/vision...origin/feat/vision` 就对了。按 [README](README.md) 安装自己需要的环境。

## 3. 每次开工：同步后再改

在自己的分支执行。若第一行显示还有未提交的文件，先处理它们。合并冲突不确定怎么改时，停下来找相关同学，别强推。

```bash
git status -sb
git pull --ff-only
git merge --no-edit origin/main
```

## 4. 完成一项工作：测试、提交、推送

只添加本次改动的文件。以下文件名、测试和提交说明按实际工作替换。

```bash
python -m unittest discover -s tests -p 'test_image_encoder.py' -v
git status --short
git add -- jittor_clip/image_encoder.py tests/test_image_encoder.py
git diff --cached
git commit -m "feat(vision): 实现图像分块投影"
git push
```

确认相关测试确实运行，`skipped` 不是通过。仓库公开，别提交权重、数据、运行目录、课程资料、个人信息或密钥。

## 5. 在 GitHub 发起 PR

1. 打开 [New pull request](https://github.com/AkirTech/CLIP_Jittor/compare)，左边 **base 选 main**，右边 **compare 选自己的分支**。
2. 核对文件列表，点 **Create pull request**。用一句话写标题，按模板填改动和测试结果，把链接发给一位组员评审。
3. 有修改意见就重复第 4 步，推到同一分支，原 PR 会更新。不要同时开另一个 PR。
4. 评审通过后由组长或指定同学选 **Create a merge commit**，**不要删除分支**。下一项任务从第 3 步开始。

## 也可以让 AI 代办第 4、5 步

在仓库里把下面这段发给编码助手，替换分支和任务。自己负责核对改动、理解结果、回应评审。

> 我是 B，分支 feat/vision，本次只提交图像分块投影和对应测试。请先读 AGENTS.md，检查改动并运行相关测试。确认范围正确且验证通过后，替我提交、推送并向 main 创建或更新 PR。不要合并。最后发我 PR 链接、提交号、测试结果和需要人工确认的问题。
