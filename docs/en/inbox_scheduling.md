# Messages and scheduling

Tuesday’s investigation appears in the session summary. Why is the project summary unchanged? **Each agent has its own queue, grouping rules and acknowledgement state.** A project agent can still be waiting for evidence after the session agent finishes.

## How a turn reaches multiple agents

The [journal](../../reme/components/connector/harness/journal.py) delivers the completed turn’s reference to each configured inbox. Each [HarnessInbox](../../reme/components/inbox/harness.py) checks the session, generation and ranges. It skips duplicate turns already queued or acknowledged. A disabled inbox does not accept new deliveries.

Suppose session `codex/s42` comes from a directory bound to `mailer`. The three destinations below are independent and relative to `remefs://`.

```text
codex/s42 · t7
├── auto_memory  → session/codex/s42/
├── auto-project → project/mailer/
└── auto-dream   → global/
```

## When does work start?

In the [default preset](../../reme/builtin/config/default.yaml), a new delivery can wake the corresponding [Cron Job](../../reme/jobs/cron.py). Wakeups coalesce over one second. Periodic checks also run without new deliveries. Each check evaluates whether a destination is eligible.

| Agent | Count together | Eligible when | Periodic check |
| --- | --- | --- | --- |
| `auto_memory` | Same harness and session | One complete turn reference is available | Every 5 minutes |
| `auto-project` | Same bound project | Five references or the oldest has waited one hour | Every minute |
| `auto-dream` | Global directory | Five references or the oldest has waited one hour | Every minute |

Two sessions in `mailer` with three and two references share one project directory and qualify together. If they belong to different projects, each waits independently unless its time threshold is met. Project grouping acknowledges and skips a turn without a matching project. Binding its directory later does not automatically replay that reference.

One hour is an eligibility threshold. Collection, the next check, model execution and index refresh take additional time. The agent can also decide to leave the summary unchanged.

## Why can five references produce several batches?

The [inbox](../../reme/components/inbox/batch.py) groups eligible references by destination and freezes a snapshot for this run. It then expands references into the items the model must read. Arrivals during processing wait for the next run. Two counts matter.

- `min_items` counts queued references when determining eligibility for each directory.
- `batch_size` and `batch_max_bytes` control packing for the model. Defaults are five input items and 32 KiB of serialized data. One turn reference can expand into several items.

An oversized delivery runs separately. When needed, [InboxParts](../../reme/components/context_agent/parts.py) provides read-only commands for the complete input in parts. If the last admitted batch fails, it can run again without waiting for five fresh entries.

## Which progress survives independently?

The [run step](../../reme/steps/context_agent/run.py) invokes a [Context Agent](./context_agent.md). After the model reads all required evidence and completes the task, the agent acknowledges the batch. Acknowledged references leave the queue. If only acknowledgement fails, remaining attempts retry that step alone to avoid repeating completed writes.

On a service running `default`, compare queue state, execution and available results.

```bash
reme manage_agent action=list agent_name=auto-project
reme manage_agent action=list_projects
reme list_context type=project project_name=mailer
```

`has_pending` indicates queued input. `running` indicates active execution. If only the first is true, check the [project bindings](./project_memory.md) and thresholds above. The last command reads published summaries and cannot tell you whether a turn was queued.

## When should you investigate? {#check}

Suppose the first input for `mailer` arrives at 10:00. At 10:20 there are four. The agent can keep waiting despite checking every minute. A fifth input at 10:25 would meet the count threshold. Without another input, the oldest one would reach the one-hour threshold at 11:00.

These are eligibility times. If nothing appears, [check the agent switch](./manage_agent.md#status) and the service log for [model errors](./model_config.md). If the note changed but the listing did not, [check the summary and index](./context.md#empty).
