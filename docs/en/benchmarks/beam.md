# BEAM

A release moves from Friday to Monday and is then put on hold after a failed test. The current date is undecided. Searching for the two dates alone can miss the update that matters.

## What do 100K and 1M mean?

100K and 1M denote histories of roughly 100,000 and one million tokens. Each conversation is ingested in order into its own workspace and can support several questions.

| History | Conversations | Questions | Mean graded score | Binary pass rate | Average query tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100K | 20 | 400 | 0.661 | 62.0% | 65.0K |
| 1M | 35 | 700 | 0.650 | 60.9% | 101.8K |

Both scores use the same answers. At 1M, the graded mean of 0.650 allows partial credit. The binary pass rate of 60.9% counts only passes. The two rows use different conversations and questions, so length alone cannot explain the gap.

## Check both lengths before reproducing

From the [archived checkout at `02256ff1`](../research.md#reproduce), follow the [setup guide](#code) for dependencies and models. Point `dataset.beam_root` to the data. The standard runner defaults to `dataset.chat_size: 1M`. Set `dataset.num_items` to `1` to try one conversation.

```bash
python benchmark/beam/run.py --config benchmark/beam/config.yaml
```

The [HoMe](../papers/home.md) experiment optimized on 100K, then evaluated the 700 questions at 1M. It reported a graded mean of 0.704 and 60.4K query tokens per question.

Both HoMe configurations default to `100K`. Keep `config_home.yaml` unchanged. In `config_home_eval.yaml` set `benchmark.variant` to `1M` and choose a fresh `test_workspace`. Verify the 35 loaded case IDs.

## Code references {#code}

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/README.md)
- [config.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config.yaml)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/run.py)
- Choose optimization cases · [config_home.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home.yaml)
- Choose evaluation cases · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home_eval.yaml)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/beam-judge/src/judge_beam/llm_judge.py)

[HoMe](../papers/home.md) · [Overview](../research.md)
