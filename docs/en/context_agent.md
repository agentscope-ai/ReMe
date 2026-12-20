# How a Context Agent handles a batch

Take `auto_memory`. Once a connector delivers messages, the agent takes pending work for one session, loads its task and Skills, reads authorized sources and updates notes. A successful run acknowledges the batch. Writes made before interruption may survive, so a retry should inspect the current note first.

## Which task handles a turn?

| Built-in task | Evidence selection | Schedule |
| --- | --- | --- |
| `auto_memory` | Group by harness and session ID | Wake on new batches and check periodically |
| `auto-project` | Group by source working directory and match a configured project | Wake on new batches and check periodically |
| `auto-dream` | Review evidence for lasting preferences | Check every five minutes by default |

ReMe acknowledges the references when the model returns `completed` and the batch is still valid. This advances only the current task. A task can finish without finding anything worth writing. To verify the result, [find the overview](./context.md) and check its sources.

## Inspect the active task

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
