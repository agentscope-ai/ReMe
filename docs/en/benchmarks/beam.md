# BEAM

A team planned a Friday release, moved it to Monday, then put it on hold after a failed test. Asked for the final date, a useful assistant says the release is on hold with no new date.

The decisive message in this illustration contains no date. A search for Friday or Monday alone can miss it.

## What do 100K and 1M mean?

They label history lengths in tokens, the units a model uses for text. K means thousand and M means million. One conversation supports many questions about order, withdrawn instructions and whether a conclusion is justified.

The archived runner ingests batches from each conversation into a workspace. The assistant searches that history. The judge returns both a graded score allowing partial credit and a binary verdict.

| History | Conversations | Questions | Mean graded score | Binary pass rate | Average query tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100K | 20 | 400 | 0.661 | 62.0% | 65.0K |
| 1M | 35 | 700 | 0.650 | 60.9% | 101.8K |

For 1M, 0.650 is the average rubric score. The binary pass rate is 60.9%. The case sets differ, so length alone cannot explain the gap.

## Check both lengths before reproducing

Run from the [historical checkout](../research.md#reproduce) after following the [setup guide](#code) for dependencies and models. Check `dataset.beam_root`. The default uses 1M. Set `dataset.num_items` to `1` to try a single conversation.

```bash
python benchmark/beam/run.py --config benchmark/beam/config.yaml
```

The standard run uses `dataset.chat_size`. A separate [HoMe](../papers/home.md) experiment optimized on 100K and evaluated on the 700 questions at 1M. It reported a score of 0.704 and 60.4K query tokens per question.

Both archived HoMe configurations can default to all 100K cases. To reproduce the cross-length experiment, inspect `variant` in `config_home_eval.yaml` and the actual `case_ids` to confirm the evaluator loaded 1M.

## Code references {#code}

The links below use historical revision `02256ff1`.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/README.md)
- Run the benchmark · [run.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/run.py)
- Choose optimization cases · [config_home.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home.yaml)
- Choose evaluation cases · [config_home_eval.yaml](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/config_home_eval.yaml)
- Judge answers · [llm_judge.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/beam-judge/src/judge_beam/llm_judge.py)

[HoMe](../papers/home.md) · [Overview](../research.md)
