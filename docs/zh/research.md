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

| 评测 | 评测范围 | 历史结果 |
| --- | --- | --- |
| [LongMemEval](./benchmarks/longmemeval.md) | cleaned-s 留出的同一组 250 题，比较 HoMe 改进前后 | 准确率从 88.8% 到 91.6%，多答对 7 题 |
| [BEAM](./benchmarks/beam.md) | 100K 历史的 400 题和 1M 历史的 700 题，分别统计 | 二元通过率分别为 62.0% 和 60.9% |
| [MemLens](./benchmarks/memlens.md) | Qwen3.8-Max，256K 历史，各方法统一计分的 189 题 | 完整图文历史答对 65.61%，ReMe Image 答对 72.49% |
| [MobileMem-Omni](./benchmarks/mobilemem.md) | Qwen3.8-Max，共 1,333 题，未完成算错 | 完整图文历史答对 46.81%，ReMe Image 答对 60.69% |
| [π-Bench](./benchmarks/pibench.md) | 五种模拟用户，检查助手有没有照顾到没明说的需求 | 主动性得分 PROC 为 0.580 |

## 文件系统性能 {#file-system-performance}

[Shell 评测](../../benchmark/performance/README_ZH.md)分别检查 Bash、ReMe Local 和 ReMe SQLite 的执行结果是否一致，以及读取、搜索小文件需要多久。可直接用报告里的原始样本重建表格。

## 看分数时，先问三个问题

1. **比较的是同一批题吗？** LongMemEval 的全量和留出集不同。BEAM 的两档历史连题目也不同，分差不能单独归因于长度。
2. **漏答怎么算？** MemLens 统一排除 6 题，余下题目未完成计零。MobileMem-Omni 保留全部题目，未完成也计零。
3. **成本算到哪一步？** 每题查询用量只反映作答阶段。估算总成本还要计入记忆构建、工具调用和评分。

## 想自己跑一次，从哪里开始？ {#reproduce}

五项历史评测使用同一次提交。在包含该提交的仓库根目录运行以下命令，创建独立目录，保留当前分支和改动。

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

按各页的“实验说明”准备独立环境、数据集和模型。先用脚本支持的最小规模，核对数据、回答和得分。外部模型调用可能产生费用。
