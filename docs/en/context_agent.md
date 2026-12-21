# How a Context Agent handles a batch

Take `auto_memory`. Once a connector delivers messages, the agent takes pending work for one session, loads its task and Skills, reads authorized sources and updates notes. A successful run acknowledges the batch. Writes made before interruption may survive, so a retry should inspect the current note first.

## Which task handles a turn?

| Built-in task | Evidence selection | Schedule |
| --- | --- | --- |
| `auto_memory` | Group by harness and session ID | Wake on new batches and check periodically |
| `auto-project` | Group by source working directory and match a configured project | Wake on new batches and check periodically |
| `auto-dream` | Review evidence for lasting preferences | Check every five minutes by default |

ReMe acknowledges the references when the model returns `completed` and the batch is still valid. This advances only the current task. A task can finish without finding anything worth writing. To verify the result, [find the overview](./context.md) and check its sources.

## Time and time zones

Agents use the application’s `timezone`, which defaults to the system time zone. AgentScope keeps its native time hints. ReMe overrides `TZ` for Codex and Claude Code child processes and leaves the host environment unchanged. With `timezone: null`, agents follow the host. If the host provides only an offset and the regional time zone cannot be identified, set an IANA name such as `Asia/Shanghai`.

ReMe leaves the current time out of system instructions and tasks. The built-in `reme` Skill explains how to use [Shell](./shell.md) to run `date` when an exact time matters. Use source timestamps for past events.

## Inspect the active task

`manage_agent` requires full workspace access and by default manages every loaded Context Agent, including plugin agents and paused agents. Pass `agent_name` to filter `action=list`. An explicit `agent_names` list on `manage_agent_step` restricts all actions to those agents. An empty list allows none. Use `service.jobs` to control client access to the management job as a whole.

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto_memory
```

Check the backlog and task source. Workspace instructions override packaged defaults. To experiment, use an isolated workspace, save the original task, then edit a complete local `task.md`.

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` replaces the entire text. Pass `agent_name` with `action=disable` or `action=enable` to pause or resume processing. Back up any override before using `action=reset_task`, which removes it and restores the packaged task.

## Which tools are available?

Internal agents use private `read_inbox` to get source references for the batch. Configuration and runtime scopes restrict tools, Skills and paths. See [memory scopes](./memory.md) and the [Skill reference](./reference/skills.md).

A session turn may span several items. The following excerpt shows the tool arguments in one item returned by `reme_read_inbox`. Pass the `reme_shell` object unchanged to the tool of the same name. To inspect an image, pass one object from the `reme_view_image` array to that tool. A single image still uses an array. The field is absent when no images are available. Message inboxes return their event data directly.

```json
{
  "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"},
  "reme_view_image": [{"path": "remefs://resource/images/example.png"}]
}
```
