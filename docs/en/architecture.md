# Architecture

Trace `reme shell` through the application framework, the ReMe file system and the Rust engine to see where a command is registered, how access is checked and what can be rebuilt from files.

![The framework dispatches a Job, ReMe checks access and reads files, and Rust processes bytes](../figure/reme5/packages.svg)

## Follow a request {#request}

Try this on the [file service](./installation.md#file-system). The first command shows the public parameters. The second prints only `first`.

```bash
reme help name=shell
reme shell cmd="printf 'first\nsecond\n' | head -n 1"
```

1. **Entry point.** The [CLI](../../reme/__main__.py) sends an [HTTP](../../app/src/services/http.py) request to `POST /jobs/shell`. MCP, [custom routes](./routes.md) and [embedded calls](./embedding.md) can reach the same Job. The framework checks visibility for the [current caller](../../app/src/core/access.py).
2. **Job.** The [file system manifest](../../reme/plugins/file_system/plugin.yaml) selects `fs_shell_step` in `defaults.jobs.shell`. The [executor](../../app/src/jobs/job.py) validates input and runs the configured steps.
3. **Step.** The [file Step](../../reme/plugins/file_system/steps/base.py) declares `Ref(FileSystem)`. [Dependency resolution](../../app/src/core/dependencies.py) selects `components.file_system.default`. The Step intersects configured permissions with the current grants for paths and commands.
4. **Component.** The [virtual Shell](./shell_engine.md) parses the pipeline. The [engine](./native_engine.md) runs `head`. For file input, [FileSystem](./memory_fs.md) checks the path and reads through the backend selected by `refs.storage`. [Python scripts](./python_engine.md) share these file permissions.

## Which plugins provide each layer? {#layers}

The [application framework](../../app/src/core/application.py) runs independently and owns configuration, dependencies, Jobs, scheduling and services. [ReMe](../../reme/core/application/host.py) adds workspace ownership, tool grants and preset selection.

| Plugin | Responsibility | Activation |
| --- | --- | --- |
| [`file-system`](../../reme/plugins/file_system/plugin.yaml) | Files, indexes, search and saved summary queries | `plugins=["file-system"]` works without a model |
| [`context`](../../reme/plugins/context/plugin.yaml) | Collectors, stored copies, inboxes, skills, memory agents and reminders | Requires `file-system`. Selecting it alone registers implementations. A [preset](./configuration.md) or custom YAML creates instances and schedules work |

## Where to look for a decision {#locations}

| What to verify | Example default path | Maintainer |
| --- | --- | --- |
| What was said | `resource/codex/` | Collector, subject to retention |
| Test evidence | `project/mailer/tue.md` | A note written by you or an agent |
| Current decision | `project/mailer/SUMMARY.md` | A summary written by hand or updated by the project agent |

The [full-text index](./indexes/full_text.md) reads the body, the [tag index](./indexes/tags.md) uses frontmatter and the [link graph](./indexes/links.md) tracks references. The [context index](./indexes/context.md) requires a summary with the right directory and format. Indexing an ordinary note does not generate a summary.

## From a conversation to a project decision {#flow}

The [default preset](../../reme/builtin/config/default.yaml) uses `refs.recipients` to route a turn to three agents. Follow just the branch for a [bound project directory](./project_memory.md#bind).

<div class="reme-flow">

1. **[Collect](./data_collection.md)** Save the transcript
2. **[Dispatch](./inbox_scheduling.md)** Queue references
3. **[Review](./context_agent.md)** Check batch evidence
4. **[Update](./memory.md)** Decide whether to revise
5. **[Refresh](./indexes/overview.md)** Index file changes

</div>

`auto_project` handles project decisions. Separately, `auto_memory` maintains session summaries and `auto_dream` reviews cross-project memory and can [send reminders](./proactive.md). Completion in one inbox says nothing about the others.

## What can be rebuilt? {#recovery}

Source files are authoritative. [Indexes and snapshots](./indexes/overview.md) can be rebuilt from surviving files. Preserve notes, handwritten summaries, project bindings and acknowledgement state. When recovering a workspace, [verify storage](./troubleshooting.md#workspace) before [comparing files and queries](./troubleshooting.md#search-check).
