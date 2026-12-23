# MobileMem-Omni

Two appointment screenshots look alike. One shows the first booking and the other confirms a change. Answering “When should I arrive tomorrow?” means finding the latest image and distinguishing check-in from the start time.

## What can the assistant see?

The archived experiment separates users and supplies each user’s raw messages and images in time order. Construction and answering receive no reference answers, evidence annotations, question types or dataset captions. A caption alone could give away the time.

The evaluation covers 1,333 official `visual_reasoning` questions. It excludes `multi_visual_reasoning`. The screenshot scenario is illustrative.

## Why divide by 1,333 when only 1,332 answers finished?

In the archived Qwen3.8-Max results, each correct judgment earned one point. Unfinished questions stayed in the denominator and scored zero.

| Method | Completed | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Full Context Image | 1,333 | 624 | 46.81% |
| ReMe Text | 1,330 | 511 | 38.33% |
| ReMe Image | 1,332 | 809 | 60.69% |

For ReMe Image, 809 divided by 1,333 yields 60.69%. The missing answer finished history processing but a later request exceeded the provider’s input limit after several searches. The three unfinished text runs hit the same limit.

[MemLens](./memlens.md) removed six cases for every method. Here unfinished cases count. The datasets also differ, so the percentages alone cannot rank methods across reports.

## Check the images before running

Run from the [historical checkout](../research.md#reproduce) after following the [setup guide](#code) for dependencies and models. Replace the two paths with the dataset root and a fresh output directory. Resolve one message’s image path under `image/` to check the extracted directory structure.

```bash
python -m benchmark.mobilemem.run --dataset /path/to/omni --output /path/to/exp-xxxx
```

For missing answers, locate the failing stage. Check the input files if history processing failed. If answering failed after several searches, inspect how much content each search added and whether it exceeded the model’s input limit.

## Code references {#code}

The links below use historical revision `02256ff1`.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/README.md)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/run.py)
- Audit examples · [_audit.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/_audit.py)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/mobilemem-judge/src/judge_mobilemem/llm_judge.py)
- Check question coverage · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/docs/en/evaluation.md)

[MemLens](../benchmarks/memlens.md) · [Overview](../research.md)
