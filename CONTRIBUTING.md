# 组员协作指南

**只在自己的分支开发，向 `main` 发 PR，另一人看过后再合并。** 五个分支已建好，不用自己新建。第一次推送前，先接受仓库协作者邀请，用自己的 GitHub 账号操作。

## 1. 找到自己的分支

| 成员 | 分支 | 负责范围 | 第一次交付 |
| --- | --- | --- | --- |
| A · 基线与数据 | `feat/baseline` | `baseline_torch/run.py`、配置、独立图像预处理及环境复现 | 32 张基线与权重，核对独立预处理，再交全量结果和复现记录 |
| B · 图像与共享层 | `feat/vision` | `image_encoder.py`、`transformer.py` | 共享层单独发 PR 请 C 评审，再交图像编码器 |
| C · 文本与分词 | `feat/text` | `text_encoder.py`、分词器 | Token ID 与基线一致，再接共享层和 EOT 池化 |
| D · 架构、集成与验证 | `feat/weights` | 项目架构与接口、`model.py`、权重加载、`verification/` | 交模型接口、加载清单及固定样本误差表；有异常再逐层排查 |
| E · 下游评估与改进 | `feat/eval` | `jittor_clip/run.py`、`evaluation/` | 交独立评估入口、全量对照表及分歧样例；改进选做 |

D 已完成项目目录设计、模块接口约定和协作流程设计，分工表中与后续模型集成分开记录。B、C 各自对照本端首末层及投影，D 负责共用工具和跨模块定位。

表中模型文件位于 `jittor_clip/`。每人维护对应测试。新增文件及交接格式见[接口与联调约定](docs/workflow.md)。

**D 和 E 怎么交接？** D 用同一批张量查“哪一层开始不同”，E 用原图和类别名查“哪些样本分错、准确率差多少”。E 调用 D 的模型，不再写一套权重加载或逐层检查。若预测不同，E 提供样本 ID、两端分数和运行版本；D 复现并定位，相关模块负责人修复。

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
