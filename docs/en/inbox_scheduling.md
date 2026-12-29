# Messages and scheduling

Why can a session show a test result before the project summary does? Agents receive, group and acknowledge messages independently. The session agent can start after one turn. The project agent usually waits for more.

## How a turn reaches multiple agents

The [collector](../../reme/plugins/context/components/connector/harness/journal.py) sends complete-turn references to each enabled agent’s [inbox](../../reme/plugins/context/components/inbox/harness.py). Each checks the session, version and line ranges, skipping queued or acknowledged references. If `codex/s42` belongs to `mailer`, the three destinations are as follows.

Each session collector lists its recipient agents under `refs.recipients`. In [the default setup](../../reme/builtin/config/default.yaml), `local_codex` delivers to `auto_memory`, `auto_project` and `auto_dream`. Replacing that list affects future deliveries from that source. Use `[]` to collect only. Disabling a processing Job allows deliveries to accumulate. Pausing an agent stops new deliveries. The [retention periods](./connector.md#retention) still apply while entries wait in the inbox.

```text
codex/s42 · t7
├── auto_memory  → session/codex/s42/
├── auto_project → project/mailer/
└── auto_dream   → global/
```

## When does work start?

In the [default preset](../../reme/builtin/config/default.yaml), notifications wake the [scheduled job](../../app/src/core/schedules.py) and coalesce for one second. Periodic checks also run without a notification. Each directory has its own count and waiting time.

| Agent | Count together | Eligible when | Periodic check | Schedule and Job |
| --- | --- | --- | --- | --- |
| `auto_memory` | Same harness and session | One complete turn reference is available | Every 5 minutes | `record_memory` → `run_auto_memory` |
| `auto_project` | Same bound project | Five references or the oldest has waited one hour | Every minute | `record_project` → `run_auto_project` |
| `auto_dream` | Global directory | Five references or the oldest has waited one hour | Every minute | `record_dream` → `run_auto_dream` |

![A project becomes eligible at the fifth reference or when its first reference has waited one hour](../figure/reme5/batch.svg)

Two sessions in one project can contribute three and two references to the same group. Separate projects wait independently. The project agent acknowledges and skips unmatched turns during grouping. Binding a directory later does not replay them.

## Why can five references produce several batches?

The [inbox](../../reme/plugins/context/components/inbox/batch.py) fixes the input list at the start of a run. New arrivals wait for the next run. Set the following options in each background agent’s `settings.inbox`.

- `min_items` counts references to determine eligibility.
- `batch_size` and `batch_max_bytes` bound each model batch. Defaults are five items or 32 KiB encoded, whichever comes first.

A long turn can produce several items. An oversized item runs alone, with [InboxParts](../../reme/plugins/context/components/agent/parts.py) supplying read commands for chunks when needed. If a batch fails or an earlier input is temporarily unavailable, the remaining inputs stay eligible without waiting for five more references. New arrivals wait for their own batch.

The inbox reads all selected turns of one session together. If their combined size across sessions exceeds the read budget, it splits the work and records the group boundary on the first partial acknowledgement. If a single session or its list of parts is too large, that session stays queued while others proceed.

When preparing a batch, the inbox drops references to expired or deleted transcripts without acknowledging them. The agent processes any remaining valid input. If every reference has expired, the run returns `skipped` without calling the model. Temporary read failures leave references queued for retry.

## Which progress survives independently?

The collector cursor, each agent’s progress and saved notes persist independently. The [scheduled step](../../reme/plugins/context/components/agent/context.py) acknowledges the whole batch when the model returns `completed` and access and input checks pass. Missed items are not automatically resent. If only acknowledgement fails, [remaining retries](./context_agent.md#retry) repeat just that step.

On a `default` service, check agent status, bindings and the project summary.

```bash
reme manage_agent action=list agent_name=auto_project
reme manage_project action=list
reme list_context type=project project_name=mailer
```

`has_pending` indicates queued input and `running` indicates active work. `list_context` only shows published summaries.

## When should you investigate? {#check}

If the first item arrives at 10:00 and the fifth at 10:25, the group qualifies at 10:25. With only four items, it qualifies at 11:00. Scheduling, inference and indexing still take time. For delays, check [agent status](./manage_agent.md#status), [model errors](./model_config.md) and [summary indexing](./context.md#empty).
