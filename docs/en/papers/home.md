# HoMe

A user says they live in Hangzhou, then reports moving to Suzhou. Today the assistant still answers Hangzhou. Where should you look?

| Observation | First place to check |
| --- | --- |
| The move was never recorded | Which messages get stored |
| Both cities were stored but only Hangzhou was retrieved | Search scope and ranking |
| Both records reached the model but it chose the old one | How the answer uses dates and updates |

Here **harness** means the code, prompts and configuration for writing, maintaining and retrieving memory and generating answers. The [connector guide](../plugins/harness_connector.md) uses the same term for the client producing chat logs.

## How does HoMe find improvements?

1. **Diagnose errors.** Save memory versions after each session and keep answer traces. Look for a shared cause across failed cases.
2. **Try a change.** Branch from any evaluated version. Screen candidates, such as marking the current address, before running a small test.
3. **Check generalization.** Ask about both the current address and last year’s address. Evaluate on unseen questions to catch changes that erase the history.

## What changed in quality and cost?

On the [LongMemEval held-out set](../benchmarks/longmemeval.md#metrics), more answers were correct and the mean token count per query fell. To estimate the cost of optimization, also count memory construction and candidate selection.

To check transfer to longer conversations, distinguish the histories used for optimization and evaluation in [the two BEAM configurations](../benchmarks/beam.md#run).

## Paper and citation

[HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) · [BibTeX](https://arxiv.org/bibtex/2611.34624)

## Code references {#code}

To investigate the same symptom in the current service, check [captured input](../connector.md#check) and compare [the summary with its evidence](../context.md#examples). This separates missing data from incorrect use of a recorded fact.

Code at `02256ff1`. See the paper for the experimental setup.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/README.md)
- Prepare a run · [prepare.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/examples/prepare.py)
- Diagnose errors · [diagnostic.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/diagnostic.py)
- Screen candidates · [candidate_gate.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/candidate_gate.py)
