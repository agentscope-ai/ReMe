# ExpG

你让助手查上周的订单。工具返回了 20 条，助手就说“上周有 20 单”。后来你发现，还有第二页。

工具调用成功了，回答却错了。ExpG 研究的是，怎样把以前用工具时吃过的亏，变成下一次能用上的提醒。

## 把一次错误变成一条有用的提示

1. **找到出错的那一步。** 对照请求、返回值和最后的回答。这里工具选对了，日期也对，问题出在助手把一页当成了全部。
2. **把相似的问题放在一起。** 订单、账单和客户名单都可能分页。保留有代表性的例子，把重复或没帮助的记录筛掉。
3. **需要的时候再提示。** 如果用户问总数，先查有没有总数字段或下一页。如果只问最近一单，确认排序后就可以停。

这是一个示意例子。要自己验证，可以换一组订单，把总数设成 21。分别问“总共有多少单”和“最近一单是什么”，同时检查答案和工具调用记录。

## 实验里怎么比？

[历史实验表](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md)把选工具、调用工具、根据结果作答分开看。以 Qwen3-32B 为例，只看第一次尝试就通过的比例（Pass@1）。

| 评测 | 未加指导 | 加上 ExpG |
| --- | ---: | ---: |
| MetaTool | 80.05% | 84.68% |
| API-Bank | 84.71% | 86.97% |
| BFCL-V3 | 65.15% | 70.72% |

以 BFCL-V3 为例，差了 5.57 个百分点。这个表没有告诉我们一次请求要多花多少钱。如果要在自己的应用里用，还得看调用次数、耗时和多读了多少提示文字。

## 原文与引用

[Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) · [BibTeX](https://arxiv.org/bibtex/2608.03403)

[Remember Me, Refine Me](./reme.md) 讲一整件事怎么做。这篇可以从一次具体的工具调用开始读。

## 参考代码

以下代码来自历史版本 `02256ff1`。代码用来帮助理解方法，复现论文时还需核对原文的实验设置。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README_ZH.md)
- [ExpG](https://github.com/WangCan1178/ExpG)
- 评估单次调用 · [parse_tool_call_result_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/parse_tool_call_result_prompt.yaml)
- 总结多次调用 · [summary_tool_memory_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/summary_tool_memory_prompt.yaml)
- 读写工具经验 · [tool_memory.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/tool_memory.py)

[回到总览](../research.md)
