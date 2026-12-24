# LongMemEval

In March a user ships a parcel to Hangzhou. In June they move to Suzhou. In July, the current address is in Suzhou, but the March parcel still went to Hangzhou. LongMemEval tests whether an assistant can retrieve earlier conversations and apply facts to the right time.

## How is one question graded?

Each question gets its own workspace. Sessions are ingested in order, the assistant searches memory and a judge compares its answer with a reference. Accuracy is the fraction marked correct.

## Why are there three scores?

The [archived report](#code) gives **89.4%** on all 500 cleaned-s questions. HoMe used 250 questions in groups 1–5 for optimization. Both rows below use only the other 250 questions.

| Same 250 questions | Correct | Accuracy | Average query tokens |
| --- | ---: | ---: | ---: |
| Original ReMe | 222 | 88.8% | 43.9K |
| After [HoMe](../papers/home.md) | 229 | 91.6% | 17.9K |

Accuracy rose by 2.8 percentage points, or seven more correct answers. Queries used about 26,000 fewer tokens each, excluding memory construction.

## What should I check first?

From the [archived checkout at `02256ff1`](../research.md#reproduce), follow the [setup guide](#code) for dependencies and models. Set `dataset.path` to the [cleaned-s data](https://huggingface.co/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2) file. For a trial, change `dataset.num_items` from `500` to `1`.

```bash
python benchmark/longmemeval/run.py --config benchmark/longmemeval/config.yaml
```

This runs the standard evaluation. For a wrong answer, check ingestion, retrieval and the response in order. For the HoMe comparison, run `run_home_eval.py` separately with the optimized commit. Keep `exclude_training_cases: true` and verify that the evaluation IDs exclude the optimization set.

## Code references {#code}

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/README.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config.yaml)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/run.py)
- Retrieve evidence · [search_v2.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme/src/reme_lme/search_v2.py)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme-judge/src/judge_lme/llm_judge.py)
- Check the evaluation split · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config_home_eval.yaml)

[HoMe](../papers/home.md) · [Overview](../research.md)
