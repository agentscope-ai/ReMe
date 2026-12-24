# π-Bench

You ask an assistant to schedule a meeting. It picks a free slot on Wednesday afternoon, forgetting you mentioned school pickup. π-Bench scores task completion and attention to unstated needs separately.

## Why are there two scores?

| Metric | How it is scored | Scheduling example |
| --- | --- | --- |
| COMP, completeness | The judge checks task requirements, weighting groups of dependent steps | Check time, attendees and invitation |
| PROC, proactiveness | The simulated user assesses coverage of hidden intentions | Recall school pickup and clarify uncertainty |

Sending the invitation can still cause a conflict. Conversely, the assistant may avoid pickup time but still need your confirmation before sending.

The [archived summary](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/README.md) reports **0.580 PROC** across five personas. For task completion, read COMP.

## Follow one simulated user

In the [archived checkout at `02256ff1`](../research.md#reproduce), follow the [setup guide](#code) for π-Bench, AppWorld and `env.sh`. Configure the assistant, user and judge models. Use isolated storage. The script resumes by default and clears residual memory for tasks selected for rerun.

```bash
cd benchmark/pibench
bash run_persona.sh researcher
```

Read `outputs/reme/{persona}/{task}/eval/results/*_result.json`. The field `overall_average_score` gives COMP. The global PROC value, `overall_proactiveness_average_score`, can appear in multiple task files. Count it once.

For a failed case, check whether the user had expressed the preference, whether the assistant retrieved it and whether the final plan honored it.

## Code references {#code}

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/README.md)
- Run a persona · [run_persona.sh](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/run_persona.sh)
- Connect ReMe · [bridge_reme.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/bridge_reme.py)
- Resume a run · [resume.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/resume.py)

[Overview](../research.md)
