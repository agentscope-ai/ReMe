# Architecture

Should a client send an email again after a timeout? Finding the record that the server accepted message 42 explains the risk of a duplicate. Choosing a retry policy for the entire project also requires knowing which conditions the team tested and where the conclusion still holds.

ReMe’s **memory infrastructure** gives agents files they can read, process and search. The **context layer** uses those files to compare new evidence with earlier findings and keep decisions current for the next task.

![Direct file tools and session processing share the same workspace](../figure/reme-overview-animated.svg)

## Where to look for a decision {#locations}

Suppose you ask, “Can we raise the retry limit to three?” Three files can mention retries, each answering a different question.

| Question | Where to look | Example |
| --- | --- | --- |
| What did we say? | [Captured sessions](./data_collection.md) under `resource/codex/` | “Consider three retries. Leave the code unchanged.” |
| What did we test? | A [topic note](./memory_files.md) such as `project/mailer/retry.md` | Deduplication worked until the server restarted. |
| What is the current policy? | The [project summary](./context.md#list-context) at `project/mailer/SUMMARY.md` | Keep one retry until deduplication survives a restart. |

Follow citations back to the evidence when available. You can also start with handwritten project notes without collecting a conversation.

## Memory as File, File as Memory

**Memory as File.** Give a decision, its evidence and the next step a stable workspace path. Here is a topic note at `remefs://project/mailer/retry.md`.

```markdown
---
description: Verify deduplication before changing the retry policy
memory_tags: [mail, retry]
---

The server accepted message 42 before the client timed out.
Replay the same ID and count deliveries.
[Tuesday's observation](tue.md)
```

**File as Memory.** Existing Markdown under an indexed root is searchable too. Open a known path directly or choose a query based on what you remember.

| Question | Query | Evidence |
| --- | --- | --- |
| Which note mentions `accepted`? | `search` | The [full-text index](./indexes/full_text.md) locates passages in the body |
| Which notes concern retries? | `list_tags`, `search` | The [tag index](./indexes/tags.md) reads `memory_tags` |
| Which notes cite Tuesday’s record? | `traverse` | The [link graph](./indexes/links.md) tracks incoming links to `tue.md` |
| How many retries does the project allow? | `list_context` | The [context index](./indexes/context.md) returns the body of the project’s `SUMMARY.md` |

The last query needs a summary written by a person or agent. Saving `retry.md` alone gives the first three queries something to find while the project summary may still be empty.

## Follow a request

After creating Monday’s and Tuesday’s notes in the [quick start](./quick_start.md#notes), look for one open task.

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

1. **Entry point.** The [CLI](../../reme/services/cli/remote.py) calls `/shell` on a running HTTP service. With the MCP service, a client can pass the same `cmd` to `reme_shell`. Each entry point exposes only the [jobs](./runtime.md) its configuration permits.
2. **Job.** The [file preset](../../reme/builtin/config/file_system.yaml) maps `shell` to `fs_shell_step`. The [job](../../reme/jobs/base.py) runs its configured steps in order.
3. **Step.** The [Shell step](../../reme/steps/file_system/execution.py) intersects the configured paths and operations with the caller’s grants. Its [Ref](../../reme/steps/file_system/_base.py) points to the file system. The [dependency resolver](../../reme/core/dependencies.py) selects `components.file_system.default`.
4. **Component.** The [memory file system](./memory_fs.md) checks the actual paths and reads through the storage backend. The [Linux-style Shell](./shell_engine.md) matches authorized text and can stop scanning after the first result. [Python CodeAct](./python_engine.md) can read the same files to deduplicate tasks.

## From conversation logs to context queries

The `file_system` preset provides file operations and all four indexes. You can query handwritten summaries without a model. The [default preset](../../reme/builtin/config/default.yaml) extends it with session watchers, inboxes and Context Agents. Configure a model and authorize session directories to [try automatic updates](./quick_start_context.md).

### How a conversation becomes a project decision {#flow}

<div class="reme-flow">

1. **Capture** Save the report of two deliveries after restart
2. **Queue** Send a reference to the inbox
3. **Review** Check the limits of the earlier test
4. **Write** Record the evidence and decision
5. **Index** Make the updated summary available to queries

</div>

Read the captured record for the original wording. Query the project summary for the current decision. With the file service alone, start at step 4 by writing your own notes and summary.

On Tuesday, retries within one process produced a single delivery. On Wednesday, restarting the server caused a duplicate. How does that change the project decision?

1. [Data collection](./data_collection.md) saves messages from authorized sessions under `resource/` with source generations and line ranges for verification.
2. [Messaging and scheduling](./inbox_scheduling.md) sends references to completed turns to three built-in agents. Each batches, processes and acknowledges its inputs independently.
3. [Memory scopes](./memory.md) determine where findings belong. `auto_memory` records test progress. With the working directory bound to `mailer`, `auto-project` can revise the project decision. `auto-dream` may leave global memory unchanged because the test reveals no cross-project preference. Plugins can maintain domain memory under their own tasks.
4. A [Context Agent](./context_agent.md) reads required inputs, checks earlier records and revises topic notes and summaries as needed. “Retries are deduplicated” might become “Verified within one process. Duplicates still occur after restart. Keep one retry for now.”
5. After the [indexes refresh](./indexes/overview.md), the query below returns the saved project summary. If someone needs to act, an authorized agent can also submit a separate [reminder](./proactive.md).

```bash
reme list_context type=project project_name=mailer
```

## Troubleshooting query results

| Symptom | What to check first |
| --- | --- |
| Search misses a new note | [Compare the source with the search result](./troubleshooting.md#search-check) and check [index readiness](./memory_search.md#refresh) |
| Search finds notes but the project summary is empty | Read `remefs://project/mailer/SUMMARY.md`. For automatic updates, [check the working directory and processing status](./project_memory.md#verify) |
| A summary survives but a citation fails | [Check the citation](./context.md#evidence) for the version, line range and read permissions |

## What needs to survive

[Back up](./backup.md#scope) the workspace and any separate storage backend, including notes, captured records, task overrides and inbox state. Indexes and [snapshots](../../reme/components/index/snapshot.py) can be rebuilt from source files. Rebuilding cannot recover deleted evidence or repeat an agent’s judgment.
