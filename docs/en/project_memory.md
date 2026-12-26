# Bind project directories

<a id="manage-project-memory"></a>Bind the frontend and backend repositories to `mailer` so conversations in either can inform the same project summary. Bindings determine where conversations belong. You can read and edit notes under `remefs://project/mailer` manually without a binding.

## Which directory goes where? {#directories}

| Example | What it holds | Where to use it |
| --- | --- | --- |
| `~/.codex/sessions` | Codex chat logs | [Capture settings](./connector.md#start) tell ReMe where to read new messages |
| `/work/mailer` | The working directory recorded during the conversation | Pass it in `paths` to `bind` below |
| `remefs://project/mailer` | Project decisions and evidence inside ReMe | [Read and edit notes](./memory_files.md) or [search the project](./memory_search.md#search) |

These locations can be on different machines. Use the full path in the second row for the binding, even if other directories have the same name.

## Bind one directory first {#bind}

[Start the context service](./quick_start_context.md#start) and run these commands in another terminal. Replace `/work/mailer` with **the working directory recorded in the session**. For remote sessions, use the absolute path recorded on the remote machine.

Codex, Claude Code and the [opt-in OpenClaw and Hermes watchers](./connector.md#sqlite) all use the working directory to match a project. OpenClaw reads `cwd` from the session header. Hermes reads `sessions.cwd`. The log or database directory is only used for capture. If the session lacks a valid absolute working directory, `auto-project` skips that turn.

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'
reme manage_agent action=list_projects project_name=mailer
```

The second command lists one entry per directory. Once you see this entry, continue working in the repo. A binding assigns conversations to a project. It neither scans your repo nor grants access to its files.

```json
[{"project_name":"mailer","path":"/work/mailer"}]
```

Supply at least one absolute path in `paths`. Single quotes keep the JSON array intact in the shell. Escape Windows paths in JSON as `["C:\\work\\mailer"]`. One invalid path rejects the entire change.

::: tip Choose a project name
A project name becomes one directory name. Pick a short, Windows-compatible name such as `mailer`, up to 255 UTF-8 bytes. Avoid `CON`, `NUL.txt`, trailing spaces and trailing periods. Collision checks ignore case and Unicode normalization differences. If you started with `Mailer`, keep that exact spelling.
:::

## Share notes across repos and split out a subdirectory

Run `bind` again to add a directory. Repeating a path keeps one copy. If the admin console has its own release schedule, give it a separate project.

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer-ui"]'
reme manage_agent action=bind project_name=admin paths='["/work/mailer/admin"]'
reme manage_agent action=list_projects
```

An exact directory can belong to only one project. **The closest matching directory wins** when both a parent and a child match.

| Session directory | Project | Why |
| --- | --- | --- |
| `/work/mailer/src` | `mailer` | Inside the backend repo |
| `/work/mailer-ui` | `mailer` | The frontend shares this project |
| `/work/mailer/admin/src` | `admin` | The child has its own binding |
| `/work/mailer-old` | None | Similar name, outside both repos |

## Check for an updated summary {#verify}

After binding, finish a real conversation in that directory. For example, tell your assistant that email 42 was delivered twice and retries should stay at one until server deduplication passes testing. Check three things.

```bash
reme list_context type=session limit=3
reme manage_agent action=list agent_name=auto-project
reme list_context type=project project_name=mailer
```

1. **Did the conversation arrive?** Look for its session summary. If missing, [check capture](./connector.md#check). The two agents process input independently. Project work can start before a session summary appears.
2. **Is the agent waiting?** By default a project becomes eligible at five inputs or when its oldest input has waited one hour. Both repos contribute. `has_pending` covers the whole agent and cannot identify a queued project.
3. **What did it record?** Read `summary` in `project.items`. Check that a possible increase after testing stayed conditional. A directory or a few notes alone may yield no summary. Inspect files with `reme shell cmd="ls remefs://project/mailer"`.

Bind before the conversations you want to include. The agent skips unmatched input when processing it. Binding later does not replay it. Restate an earlier decision and its evidence in a new conversation to bring it forward.

## Move or detach a repo {#move}

List the current bindings and keep the result. Choose the operation you need below, then list the bindings again.

```bash
reme manage_agent action=list_projects project_name=mailer
```

**Move the backend and keep the frontend.** `replace` replaces **every** binding for this project. This example moves the backend to `/new/mailer`. Include every other directory you want to keep in `paths`.

```bash
reme manage_agent action=replace project_name=mailer paths='["/new/mailer","/work/mailer-ui"]'
```

**Detach just the frontend.** With `unbind`, list only the directories to remove.

```bash
reme manage_agent action=unbind project_name=mailer paths='["/work/mailer-ui"]'
```

A batch in progress keeps its original project. ReMe checks bindings before starting each subsequent batch. Moved or detached inputs wait for the next selection without being written to or acknowledged by the old project. Removing the last directory keeps project notes and [custom task instructions](./manage_agent.md#task). After detaching a child, check whether a parent binding now picks up its conversations.

With restricted access, use `list_projects` to see visible bindings. Changes require full workspace access. See the [command schema](../../reme/steps/context_agent/manage.yaml) and [project agent](../../reme/components/context_agent/project.py).
