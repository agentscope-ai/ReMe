# Memory scopes

## Where does a decision belong?

“Keep one retry for now” came from a mail investigation. The session needs the server’s acknowledgement and the next deduplication test. The project needs the conditions for raising the retry limit. The user has made no general request to use one retry in every project.

The [default preset](../../reme/builtin/config/default.yaml) routes references to the same turn into three [inboxes](../../reme/components/inbox/harness.py). Each agent selects its own memory directory and decides independently whether to update it. Plugins can bring their own sources.

![The three built-in agents maintain session, project and global memory](../figure/reme5/scopes.svg)

| Agent | Default directory | What to keep |
| --- | --- | --- |
| auto_memory | `session/<harness>/<session_id>/` | The current goal, verified progress and next step |
| auto-project | `project/<project_name>/` | Lasting decisions, reasons and exceptions |
| auto-dream | `global/` | Preferences that apply across projects |
| auto-finance plugin | `plugin/auto-finance/` | Market developments, evidence and open questions |

## How a turn selects a directory

[Session memory](../../reme/components/context_agent/memory.py) uses both the harness and session ID. Two clients may both use `s42`, but the [session keys](../../reme/schema/context.py) `codex/s42` and `claude_code/s42` point to distinct directories.

[Project memory](../../reme/components/context_agent/project.py) matches the working directory recorded by the source. Suppose `/work` maps to `platform`, while both `/work/mailer` and `/review/mail` map to `mailer`.

| Working directory | Project | Reason |
| --- | --- | --- |
| `/work/mailer/tests` | `mailer` | The deepest matching ancestor wins |
| `/review/mail` | `mailer` | Two checkouts can share a project |
| `/work/payments` | `platform` | Only the parent matches |
| `/tmp/demo` | None | The project agent skips the turn. Other agents proceed independently |

Bindings determine where automatic project updates go. Manually creating a note under `project/mailer/` does not register a binding. See [project directory mappings](./project_memory.md).

[Global memory](../../reme/components/context_agent/dream.py) uses a shared global directory. “Start every future test report with the conclusion” gives explicit evidence for a cross-project preference. [Plugin memory](../../reme/components/context_agent/plugin.py) uses the agent name, letting each domain maintain its own evidence and update schedule.

## A summary ready for handoff

During first batch preparation the service creates an empty `SUMMARY.md` if needed. A simple “thanks” can leave it empty, so the [context index](./indexes/context.md) skips it. Once the user confirms the retry policy, the agent can write `remefs://project/mailer/SUMMARY.md`. Its plain Markdown body appears directly in the `summary` field of [list_context](./context.md).

```markdown
Reuse request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works within one process. Keep the retry limit unchanged until we test restarts. See [[./retry-checks.md|test conditions]].
```

Keep session topics focused on what the next person needs. Once a plan is implemented, combine the design and implementation notes. Keep the current approach, key tradeoffs and risks. State where each result applies in the summary, description and body. For example, “Passed on the simulator, timed out on the device.”

For project memory, aim for a short paragraph on the current state. Add one to three constraints or blockers when they affect the next step. Shorten existing summaries by moving configuration lists, test procedures and full citations to the relevant topics. This is writing guidance. The system does not truncate files to fit it.

## Optional topic notes

Keep supporting details in a sibling file such as `retry-checks.md`. The filename identifies the topic. Browse descriptions and tags with `list_frontmatter`.

```markdown
---
description: Retrying with one ID delivers once in one process. Restart behavior remains untested.
memory_tags: [retry, deduplication]
---

The client timed out after the server accepted email 42. A new ID produced another delivery. Reusing the same ID produced one delivery in total.

## Evidence

- Single-process test `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

## Maintaining notes on each batch

Even when a batch adds no facts, the agent can review the assigned summary and topic list, then read relevant notes. Keep the information the next person needs.

| Situation | Action |
| --- | --- |
| Several notes answer the same question | Merge their unique conditions, exceptions and evidence into one topic. A single remaining conclusion can return to the summary with its essential source. |
| A list in this batch fills a gap in an earlier note | Check the scope. Revise the summary, topic and description together. If the path to a script is now available but the script has yet to run, record its path and leave only the run unverified. |
| The same facts are confirmed again | Leave sufficient conclusions, conditions and evidence unchanged. Skip date updates and citation swaps. |
| The conclusion is unchanged but discussion keeps growing | Trim the text in place. Keep only reasons, test results and open tasks that affect decisions. |
| A task is complete or a claim has been disproved | Delete the stale passage. If the topic has no independent value left, verify the retained content and repair incoming links before removing the file. |

Preserve handwritten text and any rules that still apply to older versions. Age or infrequent use alone cannot establish that a record is obsolete. Keep the original if its content is uncertain or references cannot be repaired. Always keep `SUMMARY.md` in place.

When the summary stands alone, place necessary sources beside the conclusion. When you split out a topic, verify the evidence there before replacing repeated details and citations in the summary with a link. Group sources at the end of the topic. Label what each supports and list identical sources only once.

For example, if a later test confirms deduplication across restarts, update the summary, topic body and description, and remove the completed task. Increasing the retry limit still needs a separate decision. See [reme-record](https://reme.agentscope.io/en/prompts/skills#skill/reme-record).

Next, see [Data collection](./data_collection.md) to trace a turn back to its evidence.
