# Find a guide

## First run {#first-run}

Start with the [file service](./installation.md#start). Once `reme health_check` reports `"ready": true`, choose the exercise that matches your goal. Each works from an empty workspace.

| Exercise | What you need | How to check it worked |
| --- | --- | --- |
| [Explore memory](./quick_start.md) | Two terminals | Find the source notes and read the saved project decision. |
| [Connect your agent](./quick_start_agent.md) | The same service and an agent with terminal access | In a new session, read back a note written in the previous session. |
| [Summarize conversations](./quick_start_context.md) | Stop the file service, [choose a model](./model_config.md) and [approve log directories](./connector.md#start), then start the full service | Add evidence in the same session and check the updated summary. |

## Find a task {#tasks}

| Goal | Where to start |
| --- | --- |
| Hand a note to another assistant | [Connect your agent](./quick_start_agent.md). In a new session, verify the wording and path. |
| Save a note and find it later | [Choose a workspace](./file_system.md), [write and tag the note](./memory_files.md), then [find it by keyword or tag](./memory_search.md#tags). |
| Combine tasks from several notes | Find matching lines with [Shell](./shell.md). Use [Python](./python.md) to group duplicates and keep their sources. |
| Pick up yesterday’s work | [Read recent session summaries](./context.md#recent). To share decisions across repositories, [bind project directories](./project_memory.md#bind). |
| Check background work | [Check capture](./connector.md#check), then [check agent status](./manage_agent.md#status). Review decisions that need your attention in the [reminder inbox](./reminder.md#review). |
| Keep the service running | [Deploy the service](./deployment.md) with Docker Compose. After a restart, read a note at its original path. |

## Choose a connection {#choose}

Use the `mailer` decision you saved in [Explore memory](./quick_start.md#summary). Keep the same service running and choose one client.

- **[CLI](./integration.md)** – In a terminal, run `reme list_context type=project project_name=mailer` and inspect `project.items`.
- **[MCP](./mcp.md)** – Ask the assistant to call `list_context` with `{"type":"project","project_name":"mailer"}`. Open the tool trace to check the summary.
- **[HTTP API](./http_api.md)** – POST the same JSON to `/jobs/list_context` from your application. Check `success` and read `answer.project.items`.

The summary starts with `Keep one retry` and the path is `remefs://project/mailer`. The README exercise saves a [session summary](./context.md#examples), so the project list can be empty after that exercise.

## Configuration and troubleshooting {#reference}

- [Configuration files](./configuration.md) control startup settings. [Skills](./skill_config.md) give background agents shared instructions.
- [Services and permissions](./runtime.md) covers who can connect, which tools clients can use and which directories they can access.
- See the [Job API](./reference/jobs.md) for arguments and examples. If a command fails, start with [Troubleshooting](./troubleshooting.md).
