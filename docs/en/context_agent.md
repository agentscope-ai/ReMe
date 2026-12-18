# How a Context Agent handles a batch

Take `auto_memory`. Once a connector delivers messages, the agent takes pending work for one session, loads its task and Skills, reads authorized sources and updates notes. A successful run acknowledges the batch. Writes made before interruption may survive, so a retry should inspect the current note first.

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
