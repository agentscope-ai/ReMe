# Architecture

An email request timed out. Should you retry? If the server already accepted the message, a retry could deliver it twice.

ReMe’s **memory infrastructure** stores searchable files so you can check what happened. The **context layer** helps an agent compare new evidence with earlier decisions and decide whether they still apply.

![Direct file tools and session processing share the same workspace](../figure/reme-overview-animated.svg)

## Where to look for a decision {#locations}

Suppose you ask, “Can we raise the retry limit to three?” Three files can mention retries, each answering a different question.

| Question | Where to look | Example |
| --- | --- | --- |
| What did we say? | [Captured sessions](./data_collection.md) under `resource/codex/` | “Consider three retries. Leave the code unchanged.” |
| What did we test? | A [topic note](./memory_files.md) such as `project/mailer/retry.md` | Deduplication worked until the server restarted. |
| What is the current policy? | The [project summary](./context.md#list-context) at `project/mailer/SUMMARY.md` | Keep one retry until deduplication survives a restart. |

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

**File as Memory.** ReMe can also search existing Markdown in [indexed directories](./indexes/overview.md). [Search for `accepted`](./indexes/full_text.md), narrow by the [`retry` tag](./indexes/tags.md), or follow [incoming links](./indexes/links.md) from `tue.md`.

[`list_context`](./indexes/context.md) reads a separately written `SUMMARY.md`. A project with only `retry.md` can have search results and an empty summary list.

## Follow a request

After creating Monday’s and Tuesday’s notes in the [quick start](./quick_start.md#notes), look for one open task.

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

1. **Entry point.** The [CLI](../../reme/services/cli/remote.py) calls HTTP `/shell`. An MCP client passes the same `cmd` to `reme_shell`. Both follow [service permissions](./runtime.md).
2. **Job.** The [file preset](../../reme/builtin/config/file_system.yaml) tells the `shell` [job](../../reme/jobs/base.py) to run `fs_shell_step`.
3. **Step.** The [Shell step](../../reme/steps/file_system/execution.py) intersects configured access with the caller’s grants. [Dependency resolution](../../reme/core/dependencies.py) binds the step’s [`Ref`](../../reme/steps/file_system/_base.py) to `components.file_system.default`.
4. **Component.** The [file system](./memory_fs.md) checks paths and reads through storage. [Shell](./shell_engine.md) can stop at the first matching task. [Python](./python_engine.md) can process the same files.

## From conversation logs to context queries

The `file_system` preset provides file operations and all four indexes. You can query handwritten summaries without a model. The [default preset](../../reme/builtin/config/default.yaml) extends it with session watchers, inboxes and Context Agents. Configure a model and authorize session directories to [try automatic updates](./quick_start_context.md).

### How a conversation becomes a project decision {#flow}

Retries within one process worked on Tuesday. On Wednesday a service restart led to a duplicate delivery.

<div class="reme-flow">

1. **[Capture](./data_collection.md)** Save messages and line numbers
2. **[Dispatch](./inbox_scheduling.md)** Send source references
3. **[Compare](./context_agent.md)** Identify the restart failure
4. **[Update](./memory.md)** Record the retry condition
5. **[Refresh](./indexes/overview.md)** Find the new summary

</div>

`auto_memory` records session progress. After you [bind the working directory to `mailer`](./project_memory.md#bind), `auto-project` can revise the decision to “Duplicates still occur after restart. Keep one retry for now.” `auto-dream` handles cross-project memory and can [send a reminder](./proactive.md). Each agent tracks its own progress.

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
