# MobileMem-Omni

Two screenshots show an original appointment and a rescheduled one. To answer “When should I arrive tomorrow?”, the assistant must find the confirmation and distinguish check-in from the start time.

## What can the assistant see?

Each user has a separate workspace. The assistant sees original messages and images in order. Answers, evidence locations, question types and supplied captions are withheld during ingestion and answering. The 1,333 questions come from `visual_reasoning` only. The study excludes `multi_visual_reasoning`.

## Why divide by 1,333 when only 1,332 answers finished?

All questions count in the archived Qwen3.8-Max comparison. Each correct answer earns one point. Incorrect or unfinished answers earn zero.

| Method | Completed | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Full Context Image | 1,333 | 624 | 46.81% |
| ReMe Text | 1,330 | 511 | 38.33% |
| ReMe Image | 1,332 | 809 | 60.69% |

ReMe Image scored 809 ÷ 1,333 ≈ 60.69%. One image run and three text runs failed after ingestion. Repeated retrieval pushed a later request over the input limit.

## Check the images before running

From the [archived checkout at `02256ff1`](../research.md#reproduce), follow the [setup guide](#code) for dependencies and models. Point `--dataset` to the dataset root. Check that a message’s relative path resolves under `image/`. The runner creates `mobilemem/<model>` under `--output` and stops if that subdirectory exists.

```bash
python -m benchmark.mobilemem.run --dataset /path/to/omni --output /path/to/exp-xxxx
```

Check the failure stage first. For ingestion errors, inspect input files. For answer failures, check retrieval volume and request length at each step.

## Code references {#code}

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/README.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/config.yaml)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/run.py)
- Audit examples · [_audit.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/_audit.py)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/mobilemem-judge/src/judge_mobilemem/llm_judge.py)
- Check question coverage · [evaluation.md](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/docs/en/evaluation.md)

[MemLens](../benchmarks/memlens.md) · [Overview](../research.md)
