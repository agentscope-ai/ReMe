# Context Agents

Reusing a message ID prevented duplicate delivery on Tuesday. The same ID led to a second delivery after Wednesday’s restart. A Context Agent can narrow the previous conclusion to the conditions tested. See [Manage background agents](./manage_agent.md) for status and task changes.

## How one batch changes a decision

Suppose both tests ran in directories bound to `mailer`. The [scheduled step](../../reme/plugins/context/steps/run.py) passes the batch to the [project agent](../../reme/plugins/context/components/agent/project.py).

| Stage | Example |
| --- | --- |
| Prepare | Select `project/mailer/SUMMARY.md` and load the project task and the turns selected by the inbox |
| Read | Open the referenced restart test, the existing summary and the deduplication note |
| Compare | Identify the changed condition. Tuesday covered retries within a single process |
| Revise | Keep the one-retry decision and flag the failure across restarts. Preserve both test conditions and sources in a topic note |
| Acknowledge | Acknowledge the whole batch when the model returns `completed` and the access and input checks pass |

The task and model determine whether anything needs editing. A repeated report can leave the note unchanged. The [runtime](../../reme/plugins/context/components/agent/run.py) checks inputs, access and acknowledgement conditions.

## What does the model see in each batch? {#project-task}

While [preparing a batch](../../reme/plugins/context/components/agent/context.py), the agent selects the summary path and input, then renders the task. Compare these three locations in the [prompt explorer](https://reme.agentscope.io/en/prompts).

| Location | Content | When it is set |
| --- | --- | --- |
| System prompt | Role and shared instructions | At startup in a [dedicated wrapper](./agent_wrapper.md#isolation) |
| User message | Full task with the current directory and summary path substituted | One template per batch |
| `read_inbox` tool description | Selected skill names, descriptions and paths | Retries share the [same snapshot](./skill_config.md). The agent opens instructions on demand |

`get_task` returns the full template before substitution. Each batch uses one template. A workspace `TASK.md` (`source=workspace`) takes precedence. Otherwise the agent loads a localized task such as `task_zh` or falls back to `task` in the backend YAML (`source=default`).

A custom task replaces the entire user message. The system prompt already requires inbox reads. Use `{memory_dir}` for the directory and `{path}` for the summary. Sessions also accept `{harness}` and `{session_id}`, projects `{project_name}` and plugins `{agent_name}`. Unknown placeholders and JSON pass through unchanged.

All bound directories of a project share one task. [Editing or restoring the template](./manage_agent.md#task) takes effect on the next batch.

### Time and time zones

`timezone` defaults to `Asia/Shanghai`. Use an IANA zone or `null` for the host setting. This controls the agent environment. Schedules have their own `timezone`, which defaults to UTC.

ReMe leaves the current time out of system instructions and tasks. Run `date +%FT%T%z` in [Shell](./shell.md) when an exact time matters. Use source timestamps for past events.

## Which tools are available?

AgentScope, Claude Code and Codex use the agent’s configured tools. `job_tools` determines which Jobs the agent can call directly. Inbox and reminder tools retain their own authorization rules.

- [Shell](./shell.md) and [Python](./python.md) can read across sessions and projects by default. Job settings, `allowed_paths` and storage permissions determine which commands and paths are available. Skills and long-line chunks supplied for the call are temporary read-only files.
- Removing `python` from `job_tools` hides the separate tool. Shell can still call `python -c` when its commands allow Python and the Python Job is enabled on the same file system. To block that route, [restrict Shell commands](./configuration.md#commands) or disable the Python Job.
- `list_frontmatter` reads topic descriptions and tags. `update_frontmatter` changes `description` and `memory_tags`.
- [Batch preparation](../../tests/unit/test_context_tools.py) creates a missing `SUMMARY.md`. Edit its plain body in place with `*** Update File` in `apply_patch`. Keep its name and location.
- `auto_dream` and `auto-finance` can also [manage reminders](./reminder.md#roles).

Before calling the model, the agent checks Shell access to the parts and source files. Missing access keeps the batch in the [inbox](./inbox_scheduling.md).

## How do I read the current task's inputs? {#inbox}

The Context Agent calls [`read_inbox`](../../reme/plugins/context/steps/read_inbox.py) with `{}` and processes the returned `items` in order. For `parts`, run each `cmd` in order, concatenate the [chunks](../../reme/plugins/context/components/agent/parts.py) and parse the JSON. Repeating the call reads the same batch.

**Session records (`harness`).** `auto_memory`, `auto_dream` and `auto_project` receive a suggested command for each transcript segment. One turn can span multiple items. This excerpt shows an item with two images.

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

- **Read the transcript.** Start with `item["reme_shell"]["cmd"]`. For more context, use the commands available to Shell to adjust the `sed` range, search with `grep` or filter results through a pipe. In the example above, change `1,2p` to `1,10p` to see what came next.
- **Cite a batch item.** Copy its original `resource_path`, `generation`, `turn_id` and `ranges` even if you read a wider range.
- **Join long lines.** Chunks are temporary read-only files for this attempt. Run the supplied `cat` commands and join the outputs in order.
- **Inspect images.** Get the list with `images = item.get("reme_view_image", [])`. To compare the two screenshots, call `view_image` twice with `images[0]["path"]` and `images[1]["path"]` as the `path` argument. A single image still uses an array. Skip this step if the field is absent.

`reme_view_image` lists images relevant to this batch. The agent can also use `view_image` to open other images within its file permissions. Context does not check image versions. If an image has expired, changed or become unreadable, continue with the text and cite only what you can verify.

**Event messages (`message`).** Each item contains the data directly. Fields depend on the source. For example, `auto-finance` reads a news headline and its publication time from `item["title"]` and `item["published_at"]`.

Auto Finance keeps a market snapshot in one batch when it fits. Larger snapshots are grouped by symbol within the item and byte limits. If a quote is absent from a batch, keep the previous conclusion and observation time.

## File writes and inbox acknowledgement {#ack}

A file tool uses the same [file permissions](./runtime.md#reader) whether an agent or a direct caller runs the Job. The prompt tells the agent where to save notes, how to cite sources accurately and how to preserve source files and edit `SUMMARY.md` in place. Context adds no directory restrictions or special protection for summaries. Configure file system permissions to enforce read or write limits.

The [prompt](../../reme/plugins/context/steps/read_inbox.yaml) asks the agent to read the entire batch with [`read_inbox`](#inbox). The runtime does not track which segments the agent read. If the agent skips `read_inbox`, misses a segment or receives truncated output, ReMe still allows authorized writes, reminder changes and acknowledgement. These cases alone do not trigger a model retry. **Once the inbox acknowledges a batch, it will not automatically resend missed items.**

File tools read the current contents. After a file changes, ReMeFS [updates or invalidates indexes](./indexes/overview.md) as usual.

**Acknowledgement marks the selected messages as processed.** If the agent starts with three messages and a fourth arrives while it works, the inbox removes just the first three from the queue after the model returns `completed`. The fourth waits for the next run. Reading other material leaves the batch selection unchanged.

For session logs, Context rechecks the selected session versions and turns before changing reminders or acknowledging a batch. If the source text has changed or expired, the batch stays unacknowledged and completed file changes remain in place.

<a id="retry"></a>

## Where does a retry resume?

[Model execution and acknowledgement](../../reme/plugins/context/components/agent/context.py) share **three attempts** including the first call.

- A `failed` reply or a retryable exception starts a new attempt on the same batch. Check existing writes before appending.
- If the last attempt ends in a failed reply or a model error, this directory keeps the batch and all later turns. Other directories in the snapshot can finish. The run still reports the failure.
- If the last AgentScope model call ends with `content_filter`, the batch stays pending even if the model returned partial text. A normal completion can acknowledge the batch without writing a note.
- If only acknowledgement fails after a successful run, remaining attempts retry acknowledgement alone.
- Permission errors, deactivation or interruption stop the run. Committed writes may remain.

## Workspace files

Each [agent](../../reme/plugins/context/components/agent/base.py) creates its own inbox. Built-in and plugin agents both keep state in `remefs://agents/<agent_name>/`. For example, `auto-finance` tracks queued messages in `remefs://agents/auto-finance/` and writes notes in `remefs://plugin/auto-finance/`. Background agents use the following state files.

| File | Contents |
| --- | --- |
| `agent.json` | The `enabled` flag and, for the project agent, directory bindings under `projects`. Agents default to enabled with no bindings. Field names and types are checked at startup and on writes. |
| `inbox.json` | Pending inputs and processing progress maintained by the inbox. |
| `TASK.md` | An optional task override. The project agent uses `<project_name>/TASK.md` per project. Without an override, the packaged task applies. |

This example of `auto_project/agent.json` binds two directories to one project. Switching the agent on or off preserves both bindings.

```json
{
  "enabled": true,
  "projects": {"mailer": ["/work/mailer", "/work/mailer-review"]}
}
```

When the last directory is unbound, `projects` keeps the original name with an empty array if the notes directory or a custom task still exists. The project stays out of the binding list. Use its original spelling to bind it again.

When evidence calls for user action, see [Proactive monitoring and reminders](./proactive.md).
