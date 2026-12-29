# Find a guide

## First run {#first-run}

On your first run, [pick a tutorial](./introduction.md) and [verify the service](./installation.md#verify). With an existing workspace, find a task below or [choose a connection](#choose).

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

Use one of the first three clients to share a running workspace. Embed ReMe when a single application owns the workspace.

| Entry point | How to call `list_context` | Where to read the result |
| --- | --- | --- |
| [CLI](./integration.md) | `reme list_context type=project project_name=mailer` | `project.items` in the terminal |
| [HTTP](./http_api.md) | POST JSON to `/jobs/list_context` | Check `success`, then `answer.project.items` |
| [MCP](./mcp.md) | Invoke the tool with the same arguments as HTTP | The client’s tool result |
| [Python application](./embedding.md) | `await app.call("list_context", type="project", project_name="mailer")` | `result.answer["project"]["items"]` |

[Save a project summary](./quick_start.md#summary) to try this query. The README exercise creates a [session summary](./context.md#examples) instead.

## Configuration and troubleshooting {#reference}

- [Configuration files](./configuration.md) control startup settings. Choose a [model backend](./model_config.md) for automatic summaries. [Skills](./skill_config.md) give background agents shared instructions.
- [Services and permissions](./runtime.md) covers who can connect, which tools clients can use and which directories they can access.
- See the [Job API](./reference/jobs.md) for arguments and examples. If a command fails, start with [Troubleshooting](./troubleshooting.md).
