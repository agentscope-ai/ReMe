# 评测与论文总览

会议改期后，助手很快找到了旧通知，却答错了时间。查找速度、答案是否正确、能否主动发现日程冲突，需要分开评测。

## 研究论文 {#papers}

| 论文 | 它回答什么问题？ |
| --- | --- |
| [Remember Me, Refine Me](./papers/reme.md) | 一次任务做完，哪些做法值得留下？ |
| [ExpG](./papers/expg.md) | 怎样从过去的调用中学会选工具、传参数和理解返回值？ |
| [HoMe](./papers/home.md) | 助手答错了，怎样判断记忆系统该改哪里？ |

引用研究成果时，请使用论文原页的 BibTeX。引用软件时，请使用[项目 README](../../README_ZH.md) 中的引用信息。

## 记忆与上下文评测 {#memory-benchmarks}

下面五项来自[历史版本的实验材料](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark)，分数只适用于列出的模型、数据和当时的代码。

| 要验证什么 | 评测 | 阅读结果时先核对 |
| --- | --- | --- |
| 新信息能否更新旧结论，又保留历史事实 | [LongMemEval](./benchmarks/longmemeval.md#metrics) | 全量与留出集的分母 |
| 长对话中能否保留关键变化 | [BEAM](./benchmarks/beam.md#metrics) | 对话规模、题目集合、分级分数和通过率 |
| 能否从图文对话中找到证据并读对 | [MemLens](./benchmarks/memlens.md#metrics) | 各方法共同排除的题目和语义评分 |
| 截图中的细节能否用于回答 | [MobileMem-Omni](./benchmarks/mobilemem.md#metrics) | 任务子集、完成数与总题数 |
| 助手是否考虑了用户没明说的偏好 | [π-Bench](./benchmarks/pibench.md#metrics) | 任务完成度 COMP 和主动性 PROC |

## 文件系统性能 {#file-system-performance}

[Shell 评测](../../benchmark/performance/README_ZH.md)分别检查 Bash、ReMe Local 和 ReMe SQLite 的执行结果是否一致，以及读取、搜索小文件需要多久。可直接用报告里的原始样本重建表格。

测端到端成本时，把记忆构建、每次作答、工具调用和评分分开记录。下文的历史实验需要独立环境。

## 想自己跑一次，从哪里开始？ {#reproduce}

五项历史评测使用同一次提交。在包含该提交的仓库根目录运行以下命令，创建独立目录，保留当前分支和改动。

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

按各页的“实验说明”准备独立环境、数据集和模型。先用脚本支持的最小规模，核对数据、回答和得分。外部模型调用可能产生费用。
