# Find a guide

**[Search notes](./memory_search.md) for the original wording. [Query summaries](./context.md) for the latest recorded decision.** Both work with the [file service](./installation.md#start) without a model.

To have ReMe organize notes after a conversation turn, [configure a model](./model_config.md) and [choose which conversations to capture](./connector.md#start).

## Find a task {#tasks}

| Goal | Where to start |
| --- | --- |
| Hand a note to another assistant | [Connect your agent](./quick_start_agent.md). In a new session, verify the wording and path. |
| Save a note and find it later | [Choose a workspace](./file_system.md), [write and tag the note](./memory_files.md), then [find it by keyword or tag](./memory_search.md#tags). |
| Combine tasks from several notes | Find matching lines with [Shell](./shell.md). Use [Python](./python.md) to group duplicates and keep their sources. |
| Pick up yesterday’s work | [Read recent session summaries](./context.md#recent). To share decisions across repositories, [bind project directories](./project_memory.md#bind). |
| Check background work | [Check capture](./connector.md#check), then [check agent status](./manage_agent.md#status). Review decisions that need your attention in the [reminder inbox](./reminder.md#review). |
| Move to a new machine | [Back up and test a restore](./backup.md) before [deploying the service](./deployment.md). Read a known note at its original path. |

## Choose a connection {#choose}

Use the `mailer` decision you saved in [Explore memory](./quick_start.md#summary). Keep the same service running and choose one client.

- **[CLI](./integration.md)** – In a terminal, run `reme list_context type=project project_name=mailer` and inspect `project.items`.
- **[MCP](./mcp.md)** – Ask the assistant to call `reme_list_context` with `{"type":"project","project_name":"mailer"}`. Open the tool trace to check the summary.
- **[HTTP API](./http_api.md)** – POST the same JSON to `/list_context` from your application. Check `success` and read `answer.project.items`.

The summary starts with `Keep one retry` and the path is `remefs://project/mailer`. The README exercise saves a [session summary](./context.md#examples), so the project list can be empty after that exercise.

## Configuration and troubleshooting {#reference}

- [Configuration files](./configuration.md) control startup settings. [Skills](./skill_config.md) give background agents shared instructions.
- [Services and permissions](./runtime.md) covers who can connect, which tools clients can use and which directories they can access.
- See the [Job API](./reference/jobs.md) for arguments and examples. If a command fails, start with [Troubleshooting](./troubleshooting.md).
