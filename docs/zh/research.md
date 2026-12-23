# 评测与论文总览

你问助手“明天的会改到几点了？”它一秒钟就找到了上周的通知，答得很快，时间却错了。要弄清问题出在哪儿，得把三件事分开看。

- **记得准吗？** 能不能找到后来的改期消息，拿它更新旧答案？先看 [LongMemEval](./benchmarks/longmemeval.md)。
- **知道什么时候帮忙吗？** 新时间撞上了你之前说过的安排，它会不会先问一句？看 [π-Bench](./benchmarks/pibench.md)。
- **找得快吗？** 如果知道通知就在一批笔记里，搜一遍要多久？看 [Shell 实测](../../benchmark/performance/README_ZH.md)。

## 研究论文 {#papers}

| 论文 | 它回答什么问题？ |
| --- | --- |
| [Remember Me, Refine Me](./papers/reme.md) | 一次任务做完，哪些做法值得留下？ |
| [ExpG](./papers/expg.md) | 工具上次为什么调用失败？怎样让下一次少犯同样的错？ |
| [HoMe](./papers/home.md) | 助手答错了，怎样判断记忆系统该改哪里？ |

引用研究成果时，请使用论文原页的 BibTeX。引用软件时，请使用[项目 README](../../README_ZH.md) 中的引用信息。

## 记忆与上下文评测 {#memory-benchmarks}

下面五项使用[历史版本的实验材料](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark)。结果只适用于相应版本、模型与数据集。复现时请使用链接中的代码版本。

| 评测 | 这次怎么考 | 历史结果 |
| --- | --- | --- |
| [LongMemEval](./benchmarks/longmemeval.md) | cleaned-s 留出的同一组 250 题，比较 HoMe 改进前后 | 准确率从 88.8% 到 91.6%，多答对 7 题 |
| [BEAM](./benchmarks/beam.md) | 100K 历史的 400 题和 1M 历史的 700 题，分别统计 | 二元通过率分别为 62.0% 和 60.9% |
| [MemLens](./benchmarks/memlens.md) | Qwen3.8-Max，256K 历史，所有方法共同完成的 189 题 | 完整图文历史答对 65.61%，ReMe Image 答对 72.49% |
| [MobileMem-Omni](./benchmarks/mobilemem.md) | Qwen3.8-Max，共 1,333 题，未完成算错 | 完整图文历史答对 46.81%，ReMe Image 答对 60.69% |
| [π-Bench](./benchmarks/pibench.md) | 五种模拟用户，检查助手有没有照顾到没明说的需求 | 主动性得分 PROC 为 0.580 |

要看改动有没有帮助，优先比较同一模型在同一组题上的结果。BEAM 两档题目不同，不能把通过率差距都归因于对话变长。π-Bench 的主动性得分也不能换算成任务完成率。

## 文件系统性能 {#file-system-performance}

[Shell 评测](../../benchmark/performance/README_ZH.md)分别比较 Bash、ReMe Local 和 ReMe SQLite 的脚本执行结果与小文件读取、搜索耗时。报告包含原始样本、测试环境和复现命令。

## 看分数时，先问三个问题

1. **考的是同一套题吗？** 同样叫 LongMemEval，一张表测了 500 题，另一张只测了留出的 250 题。想知道改动有没有用，先找改动前后都做过的同一组题。
2. **没答完的怎么算？** MemLens 的历史报告把所有方法都放到相同的 189 题上比较。MobileMem-Omni 则保留全部 1,333 题，没答完按零分算。
3. **花了多少代价？** 答对同样多的题，如果每次只要读更少的文字，查询就可能更省。要算全程开销，还得加上事先整理记忆、调用工具和评分的成本。

## 想自己跑一次，从哪里开始？ {#reproduce}

这五个评测的脚本在旧版仓库里。可以从 ReMe 仓库根目录执行下面两行，把当时的文件放到旁边的新目录，当前分支和手头改动都留在原处。需要本地 Git 历史包含这次提交。

```bash
git worktree add --detach ../reme-benchmarks 02256ff185ab60c0c04fa9a37a33b758ff2ce606
cd ../reme-benchmarks
```

打开你要跑的那一篇，按末尾的“实验说明”准备 Python 环境、数据集和模型。先选一两道题，确认能读到数据、拿到回答、看到分数，再决定要不要跑完整套。调用外部模型可能产生费用。

只想核对 Shell 表格的话，留在当前仓库，按 [Shell 报告](../../benchmark/performance/README_ZH.md)用原始数据重新生成就行。
