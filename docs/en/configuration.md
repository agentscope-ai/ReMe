# Choose a preset

| Preset | Use it for | Source |
| --- | --- | --- |
| [file_system](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml) | An existing agent uses CLI or MCP tools | Files you write or import |
| [default](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) | Session overviews, project memory and reminders | Inherits file operations and adds connectors and model processing |

`reme start` selects `default`. Use `config=file_system` explicitly for file operations alone.

## Try Context Agent with isolated inputs

By default, ReMe watches `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the configured model. Set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL_NAME` locally for an OpenAI-compatible endpoint. Keep credentials out of Git. Start from the repository root with two empty input directories.

```bash
python -m pip install -e ".[core]"
mkdir -p .reme-shell-demo/input/codex .reme-shell-demo/input/claude
export REME_CODEX_SESSIONS="$PWD/.reme-shell-demo/input/codex"
export REME_CLAUDE_PROJECTS="$PWD/.reme-shell-demo/input/claude"
reme start config=default workspace_dir=.reme-shell-demo/context
```

Empty inputs produce no memory. To enable collection, point the variables at approved log directories before startup and create a new session there. See [sessions and memory](./connector.md).

## Customize a preset

Create `mailer.yaml` in your working directory. Use `extends: default` to inherit the preset. Override individual mapping keys and supply full replacement lists. You can also set `workspace_dir=...` at startup and override nested keys with dotted arguments. This example listens on local port 2444.

```yaml
extends: default
service:
  host: 127.0.0.1
  port: 2444
```

Stop the old server and run `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context` from the same terminal. Check with `reme health_check port=2444` from another terminal. Other guides assume port 2333.

## Tool descriptions and language

Set `language: zh` to use Chinese tool descriptions in `reme help`, MCP and agents. Tool and parameter names stay unchanged. Missing translations fall back to `description`.

Define a static description on the Job. A parameter schema can also supply `description_zh`.

```yaml
extends: default
language: zh
jobs:
  list_projects:
    description: List authorized project path bindings.
    description_zh: 列出有权访问的项目及其路径绑定。
```

For a dynamic description, omit the Job description and implement `get_description(scope)` on its single Step. The Step uses `self.prompt.prompt_format()` to render a template from the YAML file beside its Python module. For workflows with several Steps, describe the overall task on the Job.

The [Shell template](./prompts.md#tool/shell) provides writable and read-only descriptions. A Job can override the default description for ordinary calls. Context Agents use the Step’s read-only Shell description and receive the target path in their batch instructions. Editing a description never grants permissions.

[apply_patch](./prompts.md#tool/apply_patch) uses the same patch syntax for all callers. See the [multi-file example](./file_system.md#edit-multiple-files-with-one-patch). For Context Agents, `record-skill` explains the note editing rules and the file system protects YAML headers and `OVERVIEW.md`.

### Prompt conditions

A bracketed tag selects a line for the model. Rendering removes the tag. The tools enforce permissions separately. Task instructions supply the target path and queries use the authorized scope.

| Template | Conditions | Meaning |
| --- | --- | --- |
| Shell and Python | `[writable]`, `[readonly]` | Write access or read-only access |
| manage_reminder | `[sender]`, `[recipient]` | Senders list, add and cancel. Recipients list and mark read |
| read_inbox and task instructions | `[transcript]` | Session items supply arguments for reading transcripts and images |
| Task instructions | `[messages]` | Read supplied messages directly |
| Task instructions | `[session_notes]`, `[project_notes]`, `[global_notes]` | Session, project or cross-project notes |

In task instructions, `{path}` expands to the target overview path.

## Verify the active preset

Run `reme help` in a second terminal. With `file_system`, look for `shell` and `python`. With `default`, look for `list_context` and `manage_agent` as well. A service allowlist can narrow the visible commands.

- To connect multiple checkouts, [map their working directories](./context.md).
- To check processing progress, [inspect the Context Agent](./context_agent.md).
- For missing commands or empty results, [check the service and permissions](./troubleshooting.md).
