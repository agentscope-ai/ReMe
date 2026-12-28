# Context Agents

Reusing a message ID prevented duplicate delivery on Tuesday. The same ID led to a second delivery after Wednesday’s restart. A Context Agent can narrow the previous conclusion to the conditions tested. See [Manage background agents](./manage_agent.md) for status and task changes.

## How one batch changes a decision

Suppose both tests ran in directories bound to `mailer`. The [scheduled step](../../reme/plugins/context_agent/steps/run.py) passes the batch to the [project agent](../../reme/plugins/auto_project/components/agent.py).

| Stage | Example |
| --- | --- |
| Prepare | Select `project/mailer/SUMMARY.md`, the project task and available tools |
| Read | Open the referenced restart test, the existing summary and the deduplication note |
| Compare | Identify the changed condition. Tuesday covered retries within a single process |
| Revise | Keep the one-retry decision and flag the failure across restarts. Preserve both test conditions and sources in a topic note |
| Acknowledge | Confirm consumption once all required input has been read, the model completes and the batch is still valid |

The task and model determine whether anything needs editing. A repeated report can leave the note unchanged. The [runtime](../../reme/plugins/context_agent/components/agent/run.py) checks inputs, access and acknowledgement conditions.

## When can the agent write?

The runtime checks that inputs are current when the agent calls [`read_inbox`](../../reme/plugins/context_agent/steps/read_inbox.py). Session inputs provide references, so the agent still has to read the cited text.

1. For `parts`, execute each `cmd` in order, concatenate the [chunks](../../reme/plugins/context_agent/components/agent/parts.py) and parse the JSON. Skip this for inline `items`.
2. Run each [source command](#inbox). It must succeed with nonempty, untruncated output. Self-contained event messages require no transcript read.
3. Only after all required text has been read can the agent write to the target directory. Sources and skills remain read-only.

A citation gives Shell a read-only copy of the exact bytes that passed verification. ReMe checks the selected turns separately when saving a note, changing a reminder and acknowledging the batch. If the source changes after a note is saved, the note stays in place and this run stops without acknowledging the batch or repeating the write. Appended turns wait for the next run.

The inbox reads each session once per batch and splits sessions across batches to stay within the read budget. The first partial acknowledgement marks the last eligible item in each group. After a restart, the group can finish below the usual count threshold. New arrivals qualify separately. When a single session exceeds the read limit or its list of parts is too large, its turns stay queued while other sessions proceed.

<a id="retry"></a>

## Where does a retry resume?

[Model execution and acknowledgement](../../reme/plugins/context_agent/components/agent/base.py) share **three attempts** including the first call.

- Missing reads, a `failed` reply or a retryable exception require fresh reads of the same batch. Check existing writes before appending.
- If the last attempt ends in a failed reply, a model error or an incomplete read, this directory keeps the batch and all later turns. Other directories in the snapshot can finish. The run still reports the failure. Cancellation, deactivation and permission errors stop the run.
- If the last AgentScope model call ends with `content_filter`, the batch stays pending even if the model returned partial text. A normal completion can acknowledge the batch without writing a note.
- If only acknowledgement fails after a successful run, remaining attempts retry acknowledgement alone.
- Permission errors, deactivation or interruption stop the run. Committed writes may remain.

## What qualifies as a lasting preference?

`auto-dream` can record explicit preferences for future projects. Inferred habits need evidence from independent situations. Keep one-off requests and project settings local to their scope.

Tentative observations can go in `global/DRAFT.md`, marked as drafts in the body, description and tags. Drafts are searchable. Promote confirmed preferences to the summary or a topic. If the user rejects a guess, remove it without inferring the opposite.

## Workspace files

Built-in Context Agents create files under `remefs://agents/<agent_name>/` as needed. Agents derived from `PluginContextAgent` automatically use `remefs://agents/plugin/<agent_name>/`, for example `remefs://agents/plugin/auto-finance/`. The name `plugin` is reserved for this namespace.

| File | Contents |
| --- | --- |
| `agent.json` | The `enabled` flag and, for the project agent, directory bindings under `projects`. Agents default to enabled with no bindings. Field names and types are checked at startup and on writes. |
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

Each background batch starts a one-time session with the system prompt, current task and allowed tools. Codex, AgentScope and Claude Code skip session persistence for this call. Explicit user sessions remain resumable. Selected [skills](https://reme.agentscope.io/en/prompts/skills) expose their names, descriptions and paths. The agent reads full instructions through Shell on demand.

Codex omits project instructions, host skills, native memories and environment descriptions. If the configured `CODEX_HOME` contains `AGENTS.md` or `AGENTS.override.md`, the background process uses a separate `reme-context/` directory inside it. OAuth requires a separate login in that directory. Claude Code runs in bare mode, skipping `CLAUDE.md` and auto memory. Its SDK retains identity and billing markers. AgentScope omits runtime state reminders. Ordinary sessions keep their own settings.

## Time and time zones

`timezone` defaults to `Asia/Shanghai`. Use an IANA zone or `null` for the host setting. This controls the agent environment. Schedules have their own `timezone`, which defaults to UTC.

ReMe leaves the current time out of system instructions and tasks. Run `date +%FT%T%z` in [Shell](./shell.md) when an exact time matters. Use source timestamps for past events.

## Inspect the active task

`get_task` returns the full template before substitution. Each batch uses one template. A workspace `TASK.md` (`source=workspace`) takes precedence. Otherwise the agent loads a localized task such as `task_zh` or falls back to `task` in the backend YAML (`source=default`).

A custom task replaces the entire user message. The system prompt already requires inbox reads. Use `{memory_dir}` for the directory and `{path}` for the summary. Sessions also accept `{harness}` and `{session_id}`, projects `{project_name}` and plugins `{agent_name}`. Unknown placeholders and JSON pass through unchanged.

The [agent management Step](../../reme/plugins/context_agent/steps/manage.py) filters by `settings.agent_names`. An empty list permits none. In restricted workspaces, only [project listing](../../reme/plugins/auto_project/steps/manage.py) is available, filtered by readable directories.

### Customize one project's task {#project-task}

Use `agent_name=auto-project` to control the project agent. For an individual task, pass `project_name` alone. All directories bound to the project share one `TASK.md`, effective from the next batch. See [backing up and changing a task](./manage_agent.md#task).

Compare each agent’s task template, system prompt, skills and tools in [Context Agent prompts](https://reme.agentscope.io/en/prompts).

## Which tools are available?

AgentScope, Claude Code and Codex expose tools and parameters for the current batch.

- Shell and Python operate on ordinary files in the target directory under job and storage limits. Removing `python` from `job_tools` hides the separate tool. Shell can still call `python -c` when its commands allow Python and the Python Job is enabled on the same file system. To block that route, [restrict Shell commands](./configuration.md#commands) or disable the Python Job.
- `list_frontmatter` reads topic descriptions and tags. `update_frontmatter` changes `description` and `memory_tags`.
- [Batch preparation](../../tests/unit/test_context_tools.py) creates a missing `SUMMARY.md`. Edit its plain body in place with `*** Update File` in `apply_patch`. Keep its name and location.
- `auto-dream` and `auto-finance` can also [manage reminders](./reminder.md#roles).

## How do I read the current task's inputs? {#inbox}

The Context Agent calls `read_inbox` with `{}` and processes the returned `items` in order. Repeating the call reads the same batch. Use the tool names available in the current session.

**Session records (`harness`).** `auto_memory`, `auto-dream` and `auto-project` receive a command for each transcript segment. One turn can span multiple items. This excerpt shows an item with two images.

```json
{
  "items": [
    {
      "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc/messages.jsonl"},
      "reme_view_image": [
        {"path": "remefs://resource/codex/abc/images/before.png"},
        {"path": "remefs://resource/codex/abc/images/after.png"}
      ]
    }
  ]
}
```

- **Read the transcript.** Call `shell` for every item, passing `item["reme_shell"]["cmd"]` as the `cmd` argument. Use the exact command returned for that item. Keep its line ranges and skip any additional pipes. If a single line is too long, several items cite that same line. Join their outputs in the order returned. The chunk commands expire at the end of the attempt.
- **Inspect images.** Get the list with `images = item.get("reme_view_image", [])`. To compare the two screenshots, call `view_image` twice with `images[0]["path"]` and `images[1]["path"]` as the `path` argument. A single image still uses an array. Skip this step if the field is absent.

Images are optional. For each requested attachment, `view_image` checks the bytes against the SHA-256 recorded at capture before decoding them. A missing, changed or unreadable image blocks the batch from writing notes or acknowledging its inputs. ReMe rechecks viewed images before each write and again before acknowledgement. Replacing a file with identical bytes is safe.

**Event messages (`message`).** Each item contains the data directly. Fields depend on the source. For example, `auto-finance` reads a news headline and its publication time from `item["title"]` and `item["published_at"]`.

Auto Finance keeps a market snapshot in one batch when it fits. Larger snapshots are grouped by symbol within the item and byte limits. If a quote is absent from a batch, keep the previous conclusion and observation time.

When evidence calls for user action, see [Proactive monitoring and reminders](./proactive.md).
