# Architecture

An email request timed out. Should you retry? If the server already accepted the message, a retry could deliver it twice.

ReMe’s **File System** stores and indexes the evidence so you can check what happened. The **Context Layer** collects new evidence and uses agents to update decisions and summaries in those same files.

![Direct file tools and session processing share the same workspace](../figure/reme-overview-animated.svg)

## Which plugins provide each layer? {#layers}

ReMe includes eight plugins. The File System works independently. The Context Layer depends on it through `context`. Use the plugin names below in your [configuration](./configuration.md) under `plugins`. ReMe loads each shared dependency once.

| Layer | Built-in plugin | Purpose | Direct dependencies |
| --- | --- | --- | --- |
| File System | `file-system` | Read, write and index files, search notes and query saved summaries | None |
| Context Layer | `context` | Provide message inboxes and steps for collection and cleanup | `file-system` |
| Context Layer | `context-agent` | Run and manage agents with models, tools and reminders | `context` |
| Context Layer | `connector-harness` | Collect local sessions from Codex and Claude Code by default | `context` |
| Context Layer | `connector-screenshot` | Capture screenshots with a job that starts disabled | `context` |
| Context Layer | `auto-memory` | Write handoff notes for the next session | `context-agent`, `connector-harness` |
| Context Layer | `auto-dream` | Identify stable global preferences across sessions | `context-agent`, `connector-harness` |
| Context Layer | `auto-project` | Update project memory for bound directories | `context-agent`, `connector-harness` |

For example, selecting `auto-project` turns on local session collection. The separately installed `auto-finance` plugin also works in the Context Layer. It depends directly on `context-agent` alone and uses its own financial feeds. Selecting it on its own collects no local sessions or screenshots.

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

1. **Entry point.** The [CLI](../../reme/app/services/cli/commands.py) calls HTTP `/jobs/shell`. An MCP client passes the same `cmd` to `shell`. Both follow [service permissions](./runtime.md).
2. **Job.** The [file preset](../../reme/plugins/file_system/plugin.yaml) tells the `shell` [job](../../reme/app/jobs/base.py) to run `fs_shell_step`.
3. **Step.** The [Shell step](../../reme/plugins/file_system/steps/execution.py) intersects configured access with the caller’s grants. [Dependency resolution](../../reme/app/core/dependencies.py) binds the step’s [`Ref`](../../reme/plugins/file_system/steps/base.py) to `components.file_system.file-system.default`.
4. **Component.** The [file system](./memory_fs.md) checks paths and reads through storage. [Shell](./shell_engine.md) can stop at the first matching task. [Python](./python_engine.md) can process the same files.

## From conversation logs to context queries

The `file_system` preset provides file operations and all four indexes. You can query handwritten summaries without a model. The [default preset](../../reme/builtin/config/default.yaml) also enables session watchers, inboxes and Context Agents. Configure a model and authorize session directories to [try automatic updates](./quick_start_context.md).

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
| A summary survives but a citation fails | [Check the citation](./context.md#evidence) for the session generation, line range and read permissions |

## What can be rebuilt

Indexes and [snapshots](../../reme/plugins/file_system/components/index/snapshot.py) can be rebuilt from source files. Rebuilding cannot recover deleted evidence or repeat an agent’s judgment.
