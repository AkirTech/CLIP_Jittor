# AI 协作规则 · AkirTech/CLIP_Jittor

先读 [组员指南](CONTRIBUTING.md) 确认分工；改代码再读 [接口约定](docs/workflow.md)。本文件指导编码助手执行用户请求，不是自动运行的工作流。

## 1. 确认范围

- 以用户指定的成员、任务和分支为准。A → `feat/baseline`，B → `feat/vision`，C → `feat/text`，D → `feat/weights`，E → `feat/eval`。共享 Transformer 由 B 维护、C 评审。
- D 的 `feat/weights` 负责项目架构与接口、模型集成、权重校验、参考特征采集和 `verification/`；包括 `baseline_torch/export_features.py`，但不改 A 的基线协议。E 的 `feat/eval` 负责 `jittor_clip/run.py` 和 `evaluation/`，调用 D 的模型与验证函数，不复制其实现。实验产物格式变更先协调 A、D、E。
- 禁止用基线的图像张量、Token ID、特征或预测代替 Jittor 正式推理。固定输入仅用于验证，不能用全量 Top-1 接近代替逐层验证。参考特征只在 PyTorch 环境采集；Jittor 端与跨框架对照工具不可导入 torch 或 open_clip。
- 只要求检查或写代码时，不提交、不推送。只要求本地提交时，不推送。用户明确要求代发 PR 时，才一并执行必要的提交和推送。不要自动合并、批准、关闭 PR 或删除分支。
- 默认不往 main 提交或推送。不要强推、重写历史、绕过 hooks、修改全局 Git 配置或替换用户身份。不要用 reset、clean、stash 或覆盖文件来处理他人的改动。

## 2. 操作前检查

```bash
git status -sb
git branch -vv
git diff --stat
git diff --cached --stat
```

1. 核实 origin 的拉取和推送地址均为 AkirTech/CLIP_Jittor，勿输出凭据。确认当前分支与任务一致；有未提交内容时不要跨分支搬运。身份、归属或目标不清时先询问。
2. 远程操作前执行 `git fetch origin`。核对远端同名分支是否存在；检查 `git log --oneline @{u}..HEAD` 和 `git log --oneline HEAD..@{u}`，包括本地已有但尚未推送的提交。没有 upstream 时先核实跟踪关系。远端领先且工作区干净时可快进；历史分叉、冲突或出现无关提交时停下说明。
3. 开工同步时在干净的个人分支上合入 `origin/main`，不用 rebase。代提交已有改动时不要为了同步而改写工作区。先检查 `git diff --name-status origin/main...HEAD`，避免把上个任务或别人未完成的改动带进 PR。
4. 发 PR 前核对 GitHub 账号和权限。若无认证或写权限，交还用户登录或接受邀请；不要索取明文令牌、擅自 fork 或改远端。

## 3. 验证与提交

- 仓库根目录执行 `python -m unittest discover -s tests -v`，按需选择 README 中的虚拟环境。A 重点检查 test_baseline，B 检查 test_image_encoder、test_jittor，C 检查 test_text_encoder，D 在基线环境检查 test_export_features，在 Jittor 环境检查 test_jittor、test_consistency 及权重测试，E 检查 test_evaluation。变更交接协议时同时跑 test_baseline、test_consistency、test_evaluation，并核对两个框架的运行目录。改公共层时同时验证两个编码器。纯文档改动检查链接、命令和 diff 即可。
- 报告实际通过、失败、跳过和未运行项。无关框架缺失导致的跳过单列；相关测试失败或全部跳过时不要宣称通过，暂停发布并说明原因，除非用户明确要求按当前状态发草稿 PR。不要自行下载权重或启动全量实验。
- 审阅本次所有变更，含未跟踪文件。仓库公开，不提交数据、权重、运行产物、课程内部资料、个人信息或凭据；PR 描述和日志同样适用。
- 只用 `git add -- <本次文件路径>` 暂存已核实的文件。若同文件混有无关改动或暂存区已有非本任务内容，不擅自重置或一起提交。执行 `git diff --cached --check` 和 `git diff --cached`。无变更不空提交。
- 提交格式为 `类型(模块): 中文摘要`，例如 `fix(text): 修正结束标记索引`。提交后再看 `git diff --stat origin/main...HEAD`、`git diff --check origin/main...HEAD` 及分支全部待推提交，确认都是本次任务。

## 4. 代发或更新 PR

以下命令只适用于已确认的个人分支。先查询同名 PR，核对来源仓库、任务和目标，不能只凭分支名判断。

```bash
repo=AkirTech/CLIP_Jittor
branch=$(git branch --show-current)
gh pr list --repo "$repo" --state open --head "$branch" \
  --json number,title,url,baseRefName,headRefName,headRepositoryOwner,isDraft
```

- 已有同一任务、同一仓库、目标为 main 的 PR：推送会自动更新代码，返回原链接。保留人工写的说明和勾选项；需更新说明时只补充本次变化与验证结果。不同任务、异常目标或多个候选时暂停，不覆盖旧 PR。
- 确认授权后执行 `git push origin "HEAD:refs/heads/$branch"`。若被拒绝，先检查原因，不加 force。没有现存 PR 且与 main 存在实际差异时，按 [.github/pull_request_template.md](.github/pull_request_template.md) 填写中文正文到临时文件，设置 title、body_file 后执行：

```bash
gh pr create --repo "$repo" --base main --head "$branch" \
  --title "$title" --body-file "$body_file"
```

- 网络超时先重新查询远端和 PR，再决定是否重试。无法使用 gh 时，提供 GitHub 比较链接和可复制的标题、正文，不声称已经创建。
- 最后核对远端分支 SHA 和 PR 的 head、base、状态。向组员返回：**分支和短提交号、PR 链接、实际验证结果、待人工确认事项**。明确区分已本地提交、已推送和已发 PR。
