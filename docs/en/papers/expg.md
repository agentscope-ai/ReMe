# ExpG

A tool returns the first 20 orders from last week. The assistant claims there were 20 in total. ExpG turns past tool interactions into guidance for decisions such as when to fetch another page.

## Turn a mistake into useful guidance

1. **Locate the error.** Check the request, result and answer. The tool and dates were correct. The assistant treated a page as the whole result.
2. **Distill the experience.** Group pagination errors from orders, invoices and similar lists. Keep representative cases.
3. **Apply it when relevant.** For a count, check for a total or another page. For the latest order, confirm newest-first ordering and take the first result.

Try both questions on 21 orders with a page size of 20. Compare the tool calls as well as the answers.

## How was it evaluated?

The [archived results](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md) report first-attempt success (Pass@1) for Qwen3-32B.

| Benchmark | No guidance | ExpG |
| --- | ---: | ---: |
| MetaTool | 80.05% | 84.68% |
| API-Bank | 84.71% | 86.97% |
| BFCL-V3 | 65.15% | 70.72% |

BFCL-V3 improved by 5.57 percentage points. To assess cost, also measure calls, latency and extra input tokens.

## Paper and citation

[Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) · [BibTeX](https://arxiv.org/bibtex/2608.03403)

For experience across an entire task, see [Remember Me, Refine Me](./reme.md).

## Code references {#code}

Try the same check with [`list_context` pagination](../context.md#list-context) in the current service. Compare the number of entries in `items` with `total` before fetching another page.

Code at `02256ff1`. See the paper for the experimental setup.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md)
- [Authors’ ExpG repository](https://github.com/WangCan1178/ExpG)
- Evaluate one call · [parse_tool_call_result_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/parse_tool_call_result_prompt.yaml)
- Summarize past calls · [summary_tool_memory_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/summary_tool_memory_prompt.yaml)
- Store and retrieve guidance · [tool_memory.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/tool_memory.py)
