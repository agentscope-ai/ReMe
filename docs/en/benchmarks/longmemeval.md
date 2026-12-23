# LongMemEval

In March the user asks for deliveries in Hangzhou. In June they move to Suzhou. A July question about where to send a parcel calls for Suzhou. A question about the March delivery calls for the old address.

This example illustrates why LongMemEval tests both retrieval across conversations and the ability to use a fact at the right time.

## How is one question graded?

1. Create a separate workspace for the case and ingest sessions in order. Isolate the next case so records cannot leak across users.
2. Let the assistant search and read before answering. If it finds both cities, it must decide when the change took effect.
3. A judge model compares the answer with a reference. Accuracy is the fraction marked correct.

## Why are there three scores?

The [archived report](#code) gives **89.4%** on all 500 cleaned-s questions. A separate experiment used 250 questions for optimization and reserved another 250 for testing. Both rows below refer only to that held-out set.

| Same 250 questions | Correct | Accuracy | Average query tokens |
| --- | ---: | ---: | ---: |
| Original ReMe | 222 | 88.8% | 43.9K |
| After [HoMe](../papers/home.md) | 229 | 91.6% | 17.9K |

That is seven additional correct answers and about 26,000 fewer tokens per query. The token count excludes preparing the histories. Comparing 91.6% directly with 89.4% mixes different question sets.

## What should I check first?

Run from the [historical checkout](../research.md#reproduce) after following the [setup guide](#code) for dependencies and models. Place the [cleaned-s data](https://huggingface.co/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2) at the configured path. The default runs 500 cases. Start with `dataset.num_items` set to `1`.

```bash
python benchmark/longmemeval/run.py --config benchmark/longmemeval/config.yaml
```

This runs the standard evaluation. For a wrong answer, inspect ingestion, retrieved evidence and the final response in order. The HoMe comparison additionally uses `run_home_eval.py`. Check that test IDs do not overlap the optimization set.

## Code references {#code}

The links below use historical revision `02256ff1`.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/README.md)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/run.py)
- Retrieve evidence · [search_v2.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme/src/reme_lme/search_v2.py)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/lme-judge/src/judge_lme/llm_judge.py)
- Check the evaluation split · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/config_home_eval.yaml)

[HoMe](../papers/home.md) · [Overview](../research.md)
