# ExpG

查询上周订单，工具返回第一页的 20 条记录，助手就答“上周有 20 单”。ExpG 从这样的调用记录中提炼提示，帮助助手下次判断是否需要翻页。

## 把一次错误变成一条有用的提示

1. **定位错误。** 对照请求、返回值和答案。工具和日期都选对了，助手却把一页当成全部。
2. **归纳经验。** 合并订单、账单等类似的分页错误，保留有代表性的例子。
3. **按需使用。** 问总数时检查总数字段或下一页。只问最近一单时，确认按时间倒序即可取第一条。

用 21 条订单、每页 20 条做一次测试。分别问总数和最近一单，对照两次调用记录。

## 实验里怎么比？

[历史实验表](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md)记录了 Qwen3-32B 在三项评测中的首次通过率（Pass@1）。

| 评测 | 未加指导 | 加上 ExpG |
| --- | ---: | ---: |
| MetaTool | 80.05% | 84.68% |
| API-Bank | 84.71% | 86.97% |
| BFCL-V3 | 65.15% | 70.72% |

BFCL-V3 提高了 5.57 个百分点。评估使用成本还需记录调用次数、延迟和额外输入的 token 数。

## 原文与引用

[Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) · [BibTeX](https://arxiv.org/bibtex/2608.03403)

要看一整项任务的经验如何复用，读 [Remember Me, Refine Me](./reme.md)。

## 参考代码 {#code}

在当前服务中可以用 [`list_context` 的分页](../context.md#list-context)练习同一种检查。把 `items` 的长度和 `total` 对照，再决定要不要翻页。

历史实现 `02256ff1`，实验设置见原文。

- [实验说明](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README_ZH.md)
- [ExpG 作者仓库](https://github.com/WangCan1178/ExpG)
- 评估单次调用 · [parse_tool_call_result_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/parse_tool_call_result_prompt.yaml)
- 总结多次调用 · [summary_tool_memory_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/summary_tool_memory_prompt.yaml)
- 读写工具经验 · [tool_memory.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/tool_memory.py)
