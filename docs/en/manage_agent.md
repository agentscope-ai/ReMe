# Manage background agents

<a id="manage-context-agents"></a>A background agent (Context Agent) turns conversations into session notes, project decisions or long-term preferences. Check its status if a summary is missing. [Edit its task](#task) to set lasting rules, such as distinguishing proposals from confirmed decisions.

## Who is running and who is waiting? {#status}

[Start the context service](./quick_start_context.md#start). In a second terminal, list all background agents or narrow the check to session memory. [Remy](./reminder.md) receives reminders outside this list. An external assistant handles them through `reminder_inbox`.

```bash
reme manage_agent action=list
reme manage_agent action=list agent_name=auto_memory
```

```json
[{"agent_name":"auto_memory","enabled":true,"running":false,"has_pending":false}]
```

The example shows `auto_memory` enabled and idle with an empty queue. Copy the exact agent name from the full list, then follow its state.

| Observation | Next check |
| --- | --- |
| `enabled=false` | [Enable it](#pause) to resume collection for this agent, then test a new conversation |
| `running=true` | Wait for the batch to finish, then [query summaries](./context.md) |
| `has_pending=true` while idle | Check [the group size and wait time](./inbox_scheduling.md#check). If eligible, inspect service logs and [retry rules](./context_agent.md#retry) |
| Empty queue and no new summary | Check [collection progress](./connector.md). For `auto_project`, check the [directory binding](./project_memory.md#bind). The task may also have found no change worth recording |

## Pause and resume {#pause}

To pause global preference updates while keeping session notes, check `running` first. **Disabling cancels an active run.**

```bash
reme manage_agent action=disable agent_name=auto_dream
reme manage_agent action=list agent_name=auto_dream
```

While disabled, this agent stops accepting new input. Capture and other agents continue, and existing notes remain. To stop reading conversations, stop the service or adjust [capture settings](./connector.md). Resume with the following command. Conversations during the pause may be missing.

```bash
reme manage_agent action=enable agent_name=auto_dream
```

Check `reme health_check --json` for worker readiness. Review service logs if pending work never progresses.

Switching `auto_project` affects every project. To change how one project is handled, leave the agent enabled and follow the steps below.

## Edit only the mailer task {#task}

Use `manage_agent` with `agent_name` for status and switches. Use `manage_project` with `project_name` for [project bindings](./project_memory.md#bind) and templates.

Check that the service can see a directory bound to `mailer`. A summary file alone does not create a binding.

```bash
reme manage_project action=list project_name=mailer
```

If the list is empty, [bind the project directory](./project_memory.md#bind) or choose a project you can access. Then read its task.

```bash
reme manage_project action=get_task project_name=mailer
```

Check `source`. `default` means built-in rules, and `workspace` means someone has customized them. `task` is the full template. Keep placeholders such as `{project_name}`, the memory directory `{memory_dir}` and summary path `{path}`. They are filled at run time.

**Back up before editing.** The following saves the full response to `backup.json` in a temporary directory, prints the original `source` and creates `original.md` and an editable `task.md`. If no file path appears, check for errors before continuing. Stay in the same terminal. Save the backup somewhere secure for longer retention.

```bash
dir=$(mktemp -d) &&
reme manage_project action=get_task project_name=mailer --json > "$dir/backup.json" &&
python -c 'import json, sys
saved = json.load(sys.stdin)["answer"]
print(saved["source"], file=sys.stderr)
sys.stdout.write(saved["task"])' < "$dir/backup.json" > "$dir/original.md" &&
cp "$dir/original.md" "$dir/task.md" &&
echo "$dir/task.md"
```

Open the printed file, check that it contains the original task, then append a rule. For example, “Separate proposals from confirmed decisions. For any retry count, record the supporting evidence and what remains untested.”

**`update_task` replaces the whole task.** Submit the saved file. Read it back and check for `workspace` and the original rules.

```bash
reme manage_project action=update_task project_name=mailer < "$dir/task.md"
reme manage_project action=get_task project_name=mailer
```

All directories bound to `mailer` share this rule from the next batch. It lives in `remefs://agents/auto_project/mailer/TASK.md`. After new input, run `reme list_context type=project project_name=mailer` and check how proposals are recorded. Editing the task does not rewrite old notes immediately.

## Undo the edit

**Choose one** based on the original `source`. For `workspace`, restore the previous customization from the backup.

```bash
reme manage_project action=update_task project_name=mailer < "$dir/original.md"
```

For `default`, remove the override to use the current built-in task. `reset_task` keeps no edit history.

```bash
reme manage_project action=reset_task project_name=mailer
```

For session or global templates, use `reme manage_agent action=get_task agent_name=auto_memory` or specify `agent_name=auto_dream`. Only `manage_project action=list` is available for restricted project reads. Each Job can be exposed separately.

The task defines what to record. See [Skill configuration](./skill_config.md) for instructions available to the agent and [Context Agent](./context_agent.md) for tool access. See the [command schema](../../reme/plugins/context/steps/manage_agent.py) and [task implementation](../../reme/plugins/context/components/agent/context.py).
