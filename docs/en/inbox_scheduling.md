# Messages and scheduling

Why can a session show a test result before the project summary does? Agents receive, group and acknowledge messages independently. The session agent can start after one turn. The project agent usually waits for more.

## How a turn reaches multiple agents

The [collector](../../reme/components/connector/harness/journal.py) sends complete-turn references to each enabled [inbox](../../reme/components/inbox/harness.py). Each checks the session, version and line ranges, skipping queued or acknowledged references. If `codex/s42` belongs to `mailer`, the three destinations are as follows.

```text
codex/s42 · t7
├── auto_memory  → session/codex/s42/
├── auto-project → project/mailer/
└── auto-dream   → global/
```

## When does work start?

In the [default preset](../../reme/builtin/config/default.yaml), notifications wake the [scheduled job](../../reme/jobs/cron.py) and coalesce for one second. Periodic checks also run without a notification. Each directory has its own count and waiting time.

| Agent | Count together | Eligible when | Periodic check |
| --- | --- | --- | --- |
| `auto_memory` | Same harness and session | One complete turn reference is available | Every 5 minutes |
| `auto-project` | Same bound project | Five references or the oldest has waited one hour | Every minute |
| `auto-dream` | Global directory | Five references or the oldest has waited one hour | Every minute |

Two sessions in one project can contribute three and two references to the same group. Separate projects wait independently. The project agent acknowledges and skips unmatched turns during grouping. Binding a directory later does not replay them.

## Why can five references produce several batches?

The [inbox](../../reme/components/inbox/batch.py) fixes the input list at the start of a run. New arrivals wait for the next run.

- `min_items` counts references to determine eligibility.
- `batch_size` and `batch_max_bytes` bound each model batch. Defaults are five items or 32 KiB encoded, whichever comes first.

A long turn can produce several items. An oversized item runs alone, with [InboxParts](../../reme/components/context_agent/parts.py) supplying read commands for chunks when needed. If a batch fails or an earlier input is temporarily unavailable, the remaining inputs stay eligible without waiting for five more references. New arrivals wait for their own batch.

## Which progress survives independently?

The collector cursor, each agent’s progress and saved notes persist independently. The [scheduled step](../../reme/steps/context_agent/run.py) acknowledges a batch after model completion and all required reads. If only acknowledgement fails, [remaining retries](./context_agent.md#retry) repeat just that step.

On a `default` service, check agent status, bindings and the project summary.

```bash
reme manage_agent action=list agent_name=auto-project
reme manage_agent action=list_projects
reme list_context type=project project_name=mailer
```

`has_pending` indicates queued input and `running` indicates active work. `list_context` only shows published summaries.

## When should you investigate? {#check}

If the first item arrives at 10:00 and the fifth at 10:25, the group qualifies at 10:25. With only four items, it qualifies at 11:00. Scheduling, inference and indexing still take time. For delays, check [agent status](./manage_agent.md#status), [model errors](./model_config.md) and [summary indexing](./context.md#empty).
