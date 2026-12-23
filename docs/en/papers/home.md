# HoMe

A user says they live in Hangzhou, then reports moving to Suzhou. Today the assistant still answers Hangzhou. Where should you look?

| Observation | First place to check |
| --- | --- |
| The move was never recorded | Which messages get stored |
| Both cities were stored but only Hangzhou was retrieved | Search scope and ranking |
| Both records reached the model but it chose the old one | How the answer uses dates and updates |

The paper calls the code, prompts and configuration controlling these stages a **harness**. Here it means the memory pipeline. In the [connector guide](../plugins/harness_connector.md), a harness is the client producing chat logs.

## How does HoMe find improvements?

Run the original system and keep memory versions after each session along with answer traces. Go back to the step where an error arose and check for the same pattern across cases.

Try several changes. One might prioritize recent records. Another might keep the history and mark the current address. Run a small check before expanding evaluation. A new attempt can branch from any previously tested candidate.

Also ask where the user lived last year. Always picking the latest city fails that question. Reserve unseen cases to check whether a change generalizes.

## What changed in quality and cost?

The [LongMemEval comparison](../benchmarks/longmemeval.md) used the same 250 held-out questions. Correct answers went from 222 to 229. Average query usage went from 43.9K to 17.9K tokens, where K means thousand.

These counts cover queries. Building memory and evaluating candidate changes also cost money. See [BEAM](../benchmarks/beam.md) for a change in conversation length.

## Paper and citation

[HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) · [BibTeX](https://arxiv.org/bibtex/2611.34624)

## Code references

The links below use historical revision `02256ff1`. Use the code to understand the approach and check the paper for the exact experimental setup.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/README.md)
- Prepare a run · [prepare.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/examples/prepare.py)
- Diagnose errors · [diagnostic.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/diagnostic.py)
- Screen candidates · [candidate_gate.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/src/reme_home/agent/candidate_gate.py)

[LongMemEval](../benchmarks/longmemeval.md) · [BEAM](../benchmarks/beam.md) · [Overview](../research.md)
