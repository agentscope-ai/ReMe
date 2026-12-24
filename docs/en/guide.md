# Find a guide

Use the [CLI](./integration.md) in a terminal or with an assistant that can run commands. Choose [MCP](./mcp.md) if your client supports tool servers, or the [HTTP API](./http_api.md) to send requests from your application.

## What do you want to do? {#tasks}

| Goal | Steps and checks |
| --- | --- |
| Save a project convention | [Connect your agent](./quick_start_agent.md). Ask it to read the convention in a new session and check the wording and path. |
| Save a note and find it later | [Choose a workspace](./file_system.md), [write a note](./memory_files.md) and [search by keyword](./memory_search.md) to find the original sentence. |
| Deduplicate tasks across notes | Find the lines with [Shell](./shell.md). Use [Python](./python.md) to group matches while keeping the filenames and line numbers. |
| Summarize conversations | [Configure a model](./model_config.md), [choose which session folders ReMe may read](./connector.md#start) and find your latest decision in [recent summaries](./context.md#recent). |
| Share decisions across sessions | [Bind the project directories](./project_memory.md#bind), [check progress](./manage_agent.md#status) and look for the decision in the [project summary](./project_memory.md#verify). |
| Review pending decisions | Open the [reminder inbox](./reminder.md#review) and check the source and status of each reminder. |
| Move the service to another machine | [Back up and test a restore](./backup.md) before [deployment](./deployment.md). Read a saved note and check the permissions. |

## Query the same summary from different clients {#choose}

To look up a decision in the `mailer` project, connect to the same ReMe service using any of these clients.

- **[CLI](./integration.md)** – Run `reme list_context type=project project_name=mailer` and look for `project.items` in the output.
- **[MCP](./mcp.md)** – Ask your assistant to call `reme_list_context` with `{"type":"project","project_name":"mailer"}`. Open the tool call to verify the summary and path.
- **[HTTP API](./http_api.md)** – POST that JSON body to `/list_context`. Check `success` and `answer.project.items` in the response.

A new workspace has no project summaries, so an empty list is normal. You can [check the connection](./installation.md#verify) without any notes.

## Configuration and troubleshooting {#reference}

- To change defaults, choose a [configuration file](./configuration.md). To share instructions across agents, [configure a skill](./skill_config.md).
- To control who can connect and which tools they can use, see [Services and permissions](./runtime.md).
- Look up command parameters and examples in the [Job API](./reference/jobs.md). If a command fails, start with [Troubleshooting](./troubleshooting.md).
