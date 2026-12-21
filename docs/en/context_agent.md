# How a Context Agent handles a batch

Take `auto_memory`. Once a connector delivers messages, the agent takes pending work for one session, loads its task and Skills, reads authorized sources and updates notes. A successful run acknowledges the batch. Writes made before interruption may survive, so a retry should inspect the current note first.

## Which task handles a turn?

| Built-in task | Evidence selection | Schedule |
| --- | --- | --- |
| `auto_memory` | Group by harness and session ID | Wake on new batches and check periodically |
| `auto-project` | Group by source working directory and match a configured project | Wake on new batches and check periodically |
| `auto-dream` | Review evidence for lasting preferences | Check every five minutes by default |

Every attempt must successfully call `reme_read_inbox()`. ReMe acknowledges the batch only after a `completed` reply while the batch is still valid. The agent can finish without writing notes after reading the inputs. Check the [overview](./context.md) to verify results.

Each invocation allows up to three attempts, including the first. A missing read, a `failed` reply and model exceptions share that limit. Retries open a fresh session with the same inputs. If only acknowledgement fails, the remaining attempts retry that operation alone. Waiting, interruption, disabling the agent or a permission denial stops retries. Unacknowledged messages remain pending for the next invocation.

## Workspace files

Each Context Agent creates files under `remefs://agents/<agent_name>/` as needed.

| File | Contents |
| --- | --- |
| `agent.json` | The `enabled` flag and, for the project agent, directory bindings under `projects`. Agents default to enabled with no bindings. |
| `inbox.json` | Pending inputs and processing progress maintained by the inbox. |
| `TASK.md` | An optional task override. The project agent uses `<project_name>/TASK.md` per project. Without an override, the packaged task applies. |

This example of `auto-project/agent.json` binds two directories to one project. Switching the agent on or off preserves both bindings.

```json
{
  "enabled": true,
  "projects": {"mailer": ["/work/mailer", "/work/mailer-review"]}
}
```

When the last directory is unbound, `projects` keeps the original name with an empty array if the notes directory or a custom task still exists. The project stays out of the binding list. Use its original spelling to bind it again.

## Time and time zones

Agents use the application’s `timezone`, which defaults to the system time zone. AgentScope keeps its native time hints. ReMe overrides `TZ` for Codex and Claude Code child processes and leaves the host environment unchanged. With `timezone: null`, agents follow the host. If the host provides only an offset and the regional time zone cannot be identified, set an IANA name such as `Asia/Shanghai`.

ReMe leaves the current time out of system instructions and tasks. Run `date +%FT%T%z` in [Shell](./shell.md) when an exact time matters. Use source timestamps for past events.

## Inspect the active task

`manage_agent` defaults to `list` and shows loaded Context Agents, including plugins and paused agents. Pass `agent_name` to select one. With restricted workspace access, only `list_projects` is available and shows visible directory bindings. All other actions require full workspace access.

Set `agent_names` on `manage_agent_step` to restrict access to specific agents. An empty list allows none. Project operations also check that the list includes `auto-project`. Use `service.jobs` to control client access to the whole tool.

```bash
reme manage_agent action=list
reme manage_agent action=list agent_name=auto-project
reme manage_agent action=get_task agent_name=auto_memory
```

In `list`, `running` indicates an active run and `has_pending` indicates pending inputs. In `get_task`, a `source` of `workspace` means a custom task overrides the packaged `default`. To experiment, use an isolated workspace, save the original task, then edit a complete local `task.md`.

`get_task` returns the complete template before rendering. Each batch uses the workspace `TASK.md` if present. Otherwise the agent loads its own YAML file in the application language. For example, `project.yaml` defines the project task under `task` and its Chinese translation under `task_zh`. Missing translations fall back to `task`.

A custom template replaces the entire user message. Keep the instruction to call `reme_read_inbox()` and any rules you need. Only `{path}` (the target `OVERVIEW.md` path) and `{current_time}` (ISO 8601 time with a UTC offset) are substituted. Built-in agents use the application timezone. JSON examples and unknown placeholders stay intact.

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` replaces the entire text for subsequent runs. Pass `agent_name` with `action=disable` to disable the agent and cancel its current run. Use `action=enable` to resume processing. Back up any override before using `action=reset_task`, which removes it and restores the packaged task.

### Customize one project's task {#project-task}

Use `agent_name=auto-project` to check or switch the whole project agent. For one project's task, pass only `project_name`. The two names are mutually exclusive. First [bind a working directory](./context.md), then read the task. Save the complete revised text in a local `task.md`.

```bash
reme manage_agent action=get_task project_name=mailer
reme manage_agent action=update_task project_name=mailer < task.md
```

All directories bound to a project share one task. Each project starts with the packaged task. Only `update_task` writes `remefs://agents/auto-project/mailer/TASK.md`, effective from the next batch. Run `reme manage_agent action=reset_task project_name=mailer` to remove this override and restore the current packaged task. Other projects keep their own settings.

Compare each agent’s System Prompt, User Query, Skills and tools in [Context Agent prompts](./prompts.md).

## Which tools are available?

AgentScope, Claude Code and Codex show tool descriptions and parameters for the current batch. Context Agents load their configured Skills and skip the general `reme` tutorial. See [memory scopes](./memory.md) and the [Skill reference](./reference/skills.md).

- Shell and Python remain read-only even without `apply_patch`. Shell cannot start Python. Session sources and images require a grant from the current batch.
- Use [`list_notes`](./file_system.md#list-notes) to check the names and summaries of notes beside `OVERVIEW.md`. Read relevant details before creating a new note on the same topic.
- Call private `read_inbox` before editing the assigned directory. Use `apply_patch` to edit Markdown bodies and add, move or delete details. Moves preserve headers and require a new destination. The system creates `OVERVIEW.md`. You cannot overwrite, move or delete it.
- Use [`update_frontmatter`](./file_system.md#frontmatter) to set one custom field at a time. Overview identity and source fields stay protected. Senders can submit reminders, list their own records and [withdraw their own pending reminders](./reminder.md). This cannot recall delivered notifications.

## How do I read the current task's inputs? {#inbox}

The Context Agent calls `reme_read_inbox` with `{}` and processes the returned `items` in order. Repeating the call reads the same batch.

**Session records (`harness`).** `auto_memory`, `auto-dream` and `auto-project` receive a command for each transcript segment. One turn can span multiple items. This excerpt shows an item with two images.

```json
{
  "items": [
    {
      "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"},
      "reme_view_image": [
        {"path": "remefs://resource/images/before.png"},
        {"path": "remefs://resource/images/after.png"}
      ]
    }
  ]
}
```

- **Read the transcript.** Call `reme_shell(cmd=item["reme_shell"]["cmd"])` for every item. Use the exact command returned for that item. Keep its line ranges and skip any additional pipes.
- **Inspect images.** Get the list with `images = item.get("reme_view_image", [])`. To compare the two screenshots, call `reme_view_image(path=images[0]["path"], detail="high")` and then `reme_view_image(path=images[1]["path"], detail="high")`. A single image still uses an array. Skip this step if the field is absent.

**Event messages (`message`).** Each item contains the data directly. Fields depend on the source. For example, `auto-finance` reads a news headline and its publication time from `item["title"]` and `item["published_at"]`.
