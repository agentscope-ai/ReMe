# Memory scopes

## Where does a decision belong?

“Keep one retry” applies to the mail project. Someone resuming this session needs the next test. A different project may need a different policy.

The [default preset](../../reme/builtin/config/default.yaml) delivers a reference to the same turn to three [inboxes](../../reme/plugins/connector_harness/components/inbox.py). Each agent decides what belongs in its scope.

![The three built-in agents maintain session, project and global memory](../figure/reme5/scopes.svg)

| Agent | Default directory | What to keep |
| --- | --- | --- |
| auto_memory | `session/<harness>/<session_id>/` | The current goal, verified progress and next step |
| auto-project | `project/<project_name>/` | Lasting decisions, reasons and exceptions |
| auto-dream | `global/` | Preferences that apply across projects |
| auto-finance plugin | `plugin/auto-finance/` | Market developments, evidence and open questions |

## How a turn selects a directory

[Session memory](../../reme/plugins/auto_memory/components/agent.py) uses both the harness and session ID. Two clients may both use `s42`, but the [session keys](../../reme/plugins/connector_harness/sessions/identity.py) `codex/s42` and `claude_code/s42` point to distinct directories.

[Project memory](../../reme/plugins/auto_project/components/agent.py) matches the working directory recorded by the source. Suppose `/work` maps to `platform`, while both `/work/mailer` and `/review/mail` map to `mailer`.

| Working directory | Project | Reason |
| --- | --- | --- |
| `/work/mailer/tests` | `mailer` | The deepest matching ancestor wins |
| `/review/mail` | `mailer` | Two checkouts can share a project |
| `/work/payments` | `platform` | Only the parent matches |
| `/tmp/demo` | None | The project agent skips the turn. Other agents proceed independently |

Writing a note under `project/mailer/` leaves [directory bindings](./project_memory.md#bind) unchanged. An explicit preference such as “Start every future test report with the conclusion” belongs in [global memory](../../reme/plugins/auto_dream/components/agent.py). [Plugins](../../reme/plugins/context_agent/components/agent/plugin.py) keep domain notes by agent name.

## A summary ready for handoff

The service creates an empty `SUMMARY.md` as needed. Write the decision as plain Markdown without a YAML header. The [context index](./indexes/context.md) skips empty summaries and returns the body as [`summary`](./context.md). Here is `project/mailer/SUMMARY.md`.

```markdown
Reuse request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works within one process. Keep the retry limit unchanged until we test restarts. See [[./retry-checks.md|test conditions]].
```

Keep the decision, its scope and the next step together. Move test details to a topic note and distinguish environments, such as “Passed in simulation, timed out on device.”

## Optional topic notes

Keep supporting details in a sibling file such as `retry-checks.md`. The filename identifies the topic. Browse descriptions and tags with `list_frontmatter`.

```markdown
---
description: Retrying with one ID delivers once in one process. Restart behavior remains untested.
memory_tags: [retry, deduplication]
---

The client timed out after the server accepted email 42. A new ID produced another delivery. Reusing the same ID produced one delivery in total.

## Evidence

- Single-process test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

## Maintaining notes on each batch

Check the summary and topic list each batch, then read relevant notes as needed.

| Situation | Action |
| --- | --- |
| Several notes answer one question | Merge them and retain distinct conditions, exceptions and evidence |
| New evidence corrects an earlier claim | Update the summary, topic and description, then remove resolved tasks |
| A known fact is confirmed again | Keep adequate facts and sources unchanged |
| An old note has no independent value | Verify retained facts and incoming links before removing it |

Preserve handwritten text, still-valid rules and `SUMMARY.md`. Keep each source once, linking from the summary when details move to a topic. Retain originals if a reference cannot be verified or repaired.

For example, if a later test confirms deduplication across restarts, update the summary, topic body and description, and remove the completed task. Increasing the retry limit still needs a separate decision. See [reme-record](https://reme.agentscope.io/en/prompts/skills#skill/reme-record).

Next, see [Data collection](./data_collection.md) to trace a turn back to its evidence.
