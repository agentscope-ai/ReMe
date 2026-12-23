# Context Agents

On Tuesday, reusing a message ID prevented a duplicate delivery. On Wednesday, the same ID produced a duplicate after a service restart. How should a Context Agent revise the record?

To check whether your agent is processing input, [inspect its status](./manage_agent.md#status). To keep proposals separate from decisions, [review the project task](./manage_agent.md#task). The restart test below follows how an agent handles new evidence.

## How one batch changes a decision

The [scheduled step](../../reme/steps/context_agent/run.py) hands the agent a batch with a destination. If both tests belong to the bound `mailer` project, the [project agent](../../reme/components/context_agent/project.py) works inside that project directory.

| Stage | Example |
| --- | --- |
| Prepare | Select `project/mailer/SUMMARY.md`, the project task and available tools |
| Read | Open the referenced restart test, the existing summary and the deduplication note |
| Compare | Identify the changed condition. Tuesday covered retries within a single process |
| Revise | Keep the one-retry decision and flag the failure across restarts. Preserve both test conditions and sources in a topic note |
| Acknowledge | Confirm consumption once all required input has been read, the model completes and the batch is still valid |

The next agent should be able to explain when duplicates remain possible. A repeat of the same report can leave the notes unchanged. The task and model guide the decision. The runtime checks evidence, permissions and acknowledgement conditions. See `prepare`, `_execute` and `_drain` in [ContextAgent](../../reme/components/context_agent/base.py).

## When can the agent write?

**Calling `read_inbox` starts the process.** The [tool](../../reme/steps/inbox/read_inbox.py) binds the request to the active batch and revalidates its inputs. For harness input, the listing points to text that the agent still needs to read.

1. If the response contains `parts`, execute each `cmd` in order, concatenate the text and parse the JSON. These [temporary parts](../../reme/components/context_agent/parts.py) live only for the current run. Skip this step for a direct `items` response.
2. For harness input, run every supplied source command. A read counts only when the command succeeds and returns nonempty, untruncated output. Inspect images as needed. Direct event messages already contain their data.
3. The runtime grants write access to the destination only after all required text has been read. Selected skills and evidence remain read-only. Tool and storage restrictions still apply.

An agent that tries to write after reading only the final reply can therefore be denied. See [input formats](#inbox).

## Where does a retry resume?

The [inbox](../../reme/components/inbox/batch.py) acknowledges one batch at a time. Each batch allows three attempts including the first. Missing reads, a `failed` response and retryable exceptions share this budget. A model retry keeps the same input and resets read progress. If only acknowledgement fails, the remaining attempts retry acknowledgement alone. Permission denial, disabling or interruption stops current processing.

Earlier file writes can persist. Reread the current note before retrying to avoid appending evidence twice. See [Messages and scheduling](./inbox_scheduling.md) for wakeups and batching.

## What qualifies as a lasting preference?

The built-in `auto-dream` task keeps confirmed personal information that applies across unrelated projects. It can record an explicit lasting preference immediately. A preference inferred from behavior needs evidence from independent situations. One-off requests and project settings stay in session or project notes.

When a possible habit has an uncertain scope, `auto-dream` records the situation, source and open question in `global/DRAFT.md`. This ordinary searchable topic note carries a draft label in its body, `description` and `memory_tags`. The agent reviews existing drafts with each batch. It moves confirmed conclusions into `SUMMARY.md` or a topic note. If the user dismisses a guess, the agent removes that entry without inferring the opposite preference. Unconfirmed observations do not establish user requirements.

## Workspace files

Built-in Context Agents create files under `remefs://agents/<agent_name>/` as needed. Agents derived from `PluginContextAgent` automatically use `remefs://agents/plugin/<agent_name>/`, for example `remefs://agents/plugin/auto-finance/`. The name `plugin` is reserved for this namespace. On startup, an existing plugin inbox directory at the former path is moved to the new path if the destination is absent.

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

## Background task input

Each batch starts a fresh session with the configured system prompt (including names, descriptions and paths for selected Skills), the current task and its allowed tools. The agent calls `read_inbox` to read the material.

Codex omits project instructions, host skills, native memories and environment descriptions. If the configured `CODEX_HOME` contains `AGENTS.md` or `AGENTS.override.md`, the background process uses a separate `reme-context/` directory inside it. OAuth requires a separate login in that directory. Claude Code runs in bare mode, skipping `CLAUDE.md` and auto memory. Its SDK retains identity and billing markers. AgentScope omits runtime state reminders. Ordinary sessions keep their own settings.

For example, the [skill catalog](../../reme/components/context_agent/catalog.py) supplies metadata for `reme-record`. The model first sees its name, description and path. It can then use Shell to read the [full instructions](../../reme/builtin/skills/reme-record/SKILL.md) when needed.

## Time and time zones

Agents use the application’s `timezone`, which defaults to the system time zone. ReMe overrides `TZ` for Codex and Claude Code child processes and leaves the host environment unchanged. With `timezone: null`, agents follow the host. If the host provides only an offset and the regional time zone cannot be identified, set an IANA name such as `Asia/Shanghai`.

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

A custom template replaces the entire user message. The shared system prompt already requires `read_inbox`. Put the complete task in `TASK.md`. Use `{memory_dir}` for the assigned directory and `{path}` for its `SUMMARY.md`. Sessions also expose `{harness}` and `{session_id}`, projects expose `{project_name}` and plugins expose `{agent_name}`. JSON examples and unknown placeholders remain literal.

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` replaces the entire text for subsequent runs. Pass `agent_name` with `action=disable` to disable the agent and cancel its current run. Use `action=enable` to resume processing. Back up any override before using `action=reset_task`, which removes it and restores the packaged task.

### Customize one project's task {#project-task}

For backup, editing and recovery steps, see [Manage Context Agents](./manage_agent.md#task).

Use `agent_name=auto-project` to check or switch the whole project agent. For one project's task, pass only `project_name`. The two names are mutually exclusive. First [bind a working directory](./project_memory.md), then read the task. Save the complete revised text in a local `task.md`.

```bash
reme manage_agent action=get_task project_name=mailer
reme manage_agent action=update_task project_name=mailer < task.md
```

All directories bound to a project share one task. Each project starts with the packaged task. Only `update_task` writes `remefs://agents/auto-project/mailer/TASK.md`, effective from the next batch. Run `reme manage_agent action=reset_task project_name=mailer` to remove this override and restore the current packaged task. Other projects keep their own settings.

Compare each agent’s System Prompt, User Query, Skills and tools in [Context Agent prompts](https://reme.agentscope.io/en/prompts).

## Which tools are available?

AgentScope, Claude Code and Codex show tool descriptions and parameters for the current batch. Context Agents share a [Skill catalog](./skill_config.md). Each sees only its own selection. For example, an agent with `reme-record` can run `cat remefs://skills/builtin/reme-record/SKILL.md` in the batch's Shell. The instructions arrive as a tool result. See [memory scopes](./memory.md) and the [Skill reference](https://reme.agentscope.io/en/prompts/skills).

- After reading all required batch text, Shell and Python can create, replace, move and delete ordinary files inside the target directory, subject to Job and storage permissions. Shell can run `python -c` only when the batch also exposes Python. Session sources, supplied images and selected Skills remain read-only and limited to the current batch grants.
- Browse sibling filenames, descriptions and tags with [list_frontmatter](./memory_files.md#list-frontmatter). Use [update_frontmatter](./memory_files.md#frontmatter) to maintain `description` and `memory_tags` on topics.
- [Batch preparation](../../tests/unit/test_context_tools.py) creates an empty `SUMMARY.md` if missing. Use an `*** Update File` patch to write the body. Edit its plain Markdown body in place. Add, rename and delete topics as needed.
- `auto-dream` and `auto-finance` can also use `manage_reminder` to check for duplicates, submit reminders and [cancel their pending reminders](./reminder.md).

## How do I read the current task's inputs? {#inbox}

The Context Agent calls `read_inbox` with `{}` and processes the returned `items` in order. Repeating the call reads the same batch. Use the tool names available in the current session.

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

- **Read the transcript.** Call `shell` for every item, passing `item["reme_shell"]["cmd"]` as the `cmd` argument. Use the exact command returned for that item. Keep its line ranges and skip any additional pipes.
- **Inspect images.** Get the list with `images = item.get("reme_view_image", [])`. To compare the two screenshots, call `view_image` twice with `images[0]["path"]` and `images[1]["path"]` as the `path` argument. A single image still uses an array. Skip this step if the field is absent.

**Event messages (`message`).** Each item contains the data directly. Fields depend on the source. For example, `auto-finance` reads a news headline and its publication time from `item["title"]` and `item["published_at"]`.

When evidence calls for user action, see [Proactive monitoring and reminders](./proactive.md).
