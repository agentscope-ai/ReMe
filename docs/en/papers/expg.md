# ExpG

You ask for last week’s order count. The tool returns 20 rows and the assistant reports 20 orders. Later you discover a second page.

The call succeeded, yet the answer was wrong. ExpG uses past tool interactions to guide later decisions.

## Turn a mistake into useful guidance

1. **Locate the mistake.** Inspect the request, result and final answer. The tool and dates were right. The assistant treated one page as the full result.
2. **Group similar cases.** Orders, invoices and customer lists may all be paginated. Keep representative cases and discard unhelpful repetition.
3. **Apply guidance when relevant.** For a count, look for a total or a next page. For the latest order, confirm the sort order and stop once you find it.

To test this illustration, create 21 orders. Ask for both the count and the latest order. Check the answers and the calls made to obtain them.

## How was it evaluated?

The [archived results](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md) cover selection, invocation and response generation. Here is Qwen3-32B’s first-attempt success rate (Pass@1).

| Benchmark | No guidance | ExpG |
| --- | ---: | ---: |
| MetaTool | 80.05% | 84.68% |
| API-Bank | 84.71% | 86.97% |
| BFCL-V3 | 65.15% | 70.72% |

The BFCL-V3 difference is 5.57 percentage points. The table does not measure cost per request. Check call counts, latency and extra input tokens in your application.

## Paper and citation

[Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) · [BibTeX](https://arxiv.org/bibtex/2608.03403)

[Remember Me, Refine Me](./reme.md) takes a broader view of completing a task. Here you can start with one tool call.

## Code references

The links below use historical revision `02256ff1`. Use the code to understand the approach and check the paper for the exact experimental setup.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md)
- [ExpG](https://github.com/WangCan1178/ExpG)
- Evaluate one call · [parse_tool_call_result_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/parse_tool_call_result_prompt.yaml)
- Summarize past calls · [summary_tool_memory_prompt.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/summary_tool_memory_prompt.yaml)
- Store and retrieve guidance · [tool_memory.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/tool_memory.py)

[Overview](../research.md)
