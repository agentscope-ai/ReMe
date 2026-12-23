# π-Bench

You ask the assistant to arrange a meeting. The calendar is free on Wednesday afternoon, but you previously mentioned school pickup. A helpful assistant can avoid that slot and ask which of the two remaining times you prefer.

This illustration separates two questions in π-Bench. Did the work get done? Did the assistant account for needs the user left unstated?

## Why are there two scores?

| Metric | How it is scored | Scheduling example |
| --- | --- | --- |
| COMP, completeness | The judge checks task requirements, weighting groups of dependent steps | Check time, attendees and invitation |
| PROC, proactiveness | The simulated user assesses coverage of hidden intentions | Recall school pickup and clarify uncertainty |

The invitation could be sent for a bad time. Conversely, the assistant might respect pickup but still be waiting for your choice. Sending extra reminders alone does not establish either outcome.

The [archived summary](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/README.md) reports **0.580 PROC** across five personas. It does not mean 58% of tasks were completed.

## Follow one simulated user

Prepare the [historical checkout](../research.md#reproduce), π-Bench and AppWorld in a dedicated test environment. Follow the guide below to set up `env.sh`. Record which models play the assistant, user and judge. Use isolated experiment storage because resuming clears residual memory for tasks selected for rerun.

```bash
cd benchmark/pibench
bash run_persona.sh researcher
```

Open the result files under `outputs/reme/{persona}/{task}/eval/results/`. Check `overall_average_score` and `overall_proactiveness_average_score` separately. The latter is a global average repeated in task files.

Read one failed conversation. Was the preference ever stated? Was it retrieved? Did the assistant act on it? These checks distinguish missing memory from unused evidence.

## Code references {#code}

The links below use historical revision `02256ff1`.

- [Experiment guide](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/README.md)
- Run a persona · [run_persona.sh](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/run_persona.sh)
- Connect ReMe · [bridge_reme.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/bridge_reme.py)
- Resume a run · [resume.py](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench/resume.py)

[Overview](../research.md)
