# Configuration files

Use `file_system` to edit notes and query saved summaries. Choose `default` or a model variant to process new conversations in the background. Start with two visible changes. Use a different port and show command help in Chinese.

## Pick a preset

| Goal | Command | Model required by ReMe? |
| --- | --- | --- |
| Edit files, search and read summaries | `reme start config=file_system` | No |
| Process conversations with Codex | `reme start` | Yes |
| Process with AgentScope | `reme start config=default_as` | Yes |
| Process with Claude Code | `reme start config=default_cc` | Yes |

The [file preset](../../reme/builtin/config/file_system.yaml) already supports `list_context`. The [default preset](../../reme/builtin/config/default.yaml) adds capture, background processing and reminders. Before enabling it, check [Model configuration](./model_config.md) and decide which conversations the model may receive.

## Create your own configuration

Create `mailer.yaml` in the launch directory. The first line inherits the file preset. The remaining lines specify your changes.

```yaml
extends: file_system
language: zh
service:
  host: 127.0.0.1
  port: 2444
```

Start it in terminal one. The demo uses a separate workspace to keep your regular notes untouched.

```bash
reme start config=mailer.yaml workspace_dir=.reme-mailer
```

Verify in terminal two. Expect `healthy`, then a Chinese description of `shell`. Command and parameter names stay in English.

```bash
reme health_check port=2444
reme help job=shell port=2444
```

## Override a setting for one run

Stop the demo with Ctrl+C in terminal one. Restart on port 2555 without editing the YAML. Check with `reme health_check port=2555` in terminal two.

```bash
reme start config=mailer.yaml workspace_dir=.reme-mailer service.port=2555
```

- Use `service.port` to start a listener and `port` to connect to it. Dots select nested settings. See [argument parsing](../../reme/config/arguments.py).
- When [merging settings](../../reme/config/loader.py), overriding `service.port` preserves `service.host`. Lists replace the previous list. For example, `skills: [custom/team-review]` drops both built-in skills. Supply the new backend’s settings when changing a component’s `backend`.

## Where do environment values come from?

Put one setting per line in `.env`, such as `LLM_MODEL_NAME=your-model-name`. Use `${LLM_MODEL_NAME}` in YAML to read it or `${LLM_MODEL_NAME:-fallback}` to supply a value when undefined. Names must match the configuration.

[ReMe](../../reme/config/environment.py) uses the first `.env` found in the working directory or up to five parent directories. Exported shell variables take precedence. Restart after edits and keep secrets out of source control.

## Choose session directories {#roots}

With `reme start`, Codex defaults to `~/.codex/sessions` and Claude Code to `~/.claude/projects`. Selected content goes to the configured model. To restrict collection to specific directories, override both sources at startup.

```bash
mkdir -p .reme-demo/codex .reme-demo/claude
reme start workspace_dir=.reme-demo/workspace \
  components.connector.local_codex.root="$PWD/.reme-demo/codex" \
  components.connector.local_claude.root="$PWD/.reme-demo/claude"
```

This example uses two fresh directories. Replace each `root` with the absolute path to an allowed log directory. CLI options take precedence over `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS`. When switching roots, use a fresh workspace to avoid reusing the previous source’s cursor. See [Explore context](./quick_start_context.md#start).

## Configure skills {#skills}

For an external assistant, see [Connect your agent](./quick_start_agent.md). To teach background agents your team’s rules, see [Skill configuration](./skill_config.md). For command restrictions, see [Services and permissions](./runtime.md).

## Advanced settings

### Limit Shell and Python commands {#commands}

Set `commands` once on the file system to share an allowlist across Shell and Python. This example allows both to use `cat`, `grep` and `rg`. It also lets Shell run scripts with `python -c`.

```yaml
extends: file_system
components:
  file_system:
    default:
      commands: [cat, grep, rg, python]
```

**Give an agent just Shell.** Set `service.jobs: [shell]` or the agent's `job_tools` to `[shell]`. Shell still accepts `python` and `python3` by default. Both use the `python` permission. Without a Python Job the sandbox inherits Shell grants. When a Python Step is configured on the same file system, its restrictions also apply even if the Job is hidden. To disable only the Shell entry point, omit both spellings from the Shell Step's command allowlist.

The default preset allows all registered commands. Omit `commands` to inherit the parent setting. With `commands: []`, no commands are available, but the standalone `reme python` job can still run computations. Set `jobs.python.enabled` to `false` to disable both the Python job and `python -c` in Shell.

To limit Python to reading and searching the project directory, append this block to the same file. Shell retains the commands listed above.

```yaml
jobs:
  python:
    steps:
      - backend: fs_python_step
        commands: [cat, rg]
        read_paths: [project_dir]
        write_paths: []
```

Run `print(sorted(vars(reme)))` in `reme python` to see `['cat', 'rg']`. The `fs_shell_step` also accepts `commands`. When Shell starts Python, both steps' restrictions apply. ReMe checks [paths and write access](./runtime.md) separately from the command allowlist.

When upgrading, remove `python.exposed_ops` and Step `ops`. For Python-only restrictions, set `commands` on `fs_python_step`. Keep the intersection of any existing limits. List `grep` and `rg` separately.

### Tool descriptions and language

Built-in tool descriptions are available in English (the default) and Chinese. Set `language` to select descriptions for `reme help`, MCP and agents. Tool and parameter names stay unchanged.

Use `description` for the default text and `description_<language>` for translations on Jobs and parameter schemas. ReMe uses the lowercase primary language code, so both `zh-CN` and `ZH_cn` select `description_zh`. Missing or blank translations fall back to the default. Tools expose only the selected `description`.

A Job with a single Step can use that Step's default description and parameter schema. The `manage_agent` parameter schema lives in `reme/steps/context_agent/manage.yaml`. Job configuration can override the Step's parameter defaults.

```yaml
extends: default
language: zh
jobs:
  manage_agent:
    description: Check agent status and manage agents, project bindings and recording tasks.
    description_zh: 查看和启停 Agent，管理项目绑定和整理任务。
```

Prompts and built-in Skills follow the same lookup order. ReMe selects `task_zh` before `task`, and `reme-cli_zh/SKILL.md` before `reme-cli/SKILL.md`.

For a dynamic description, omit the Job description and implement `get_description(scope)` on its single Step. The Step uses `self.prompt.prompt_format()` to render a template from the YAML file beside its Python module. For workflows with several Steps, describe the overall task on the Job.

[Shell](https://reme.agentscope.io/en/prompts#tool/shell) and [Python](https://reme.agentscope.io/en/prompts#tool/python) use the Job's description for all callers. Write operations require authorization. Context Agents can write to their assigned directory after reading the batch.

[apply_patch](https://reme.agentscope.io/en/prompts#tool/apply_patch) uses the same patch syntax for all callers. See the [multi-file example](./memory_files.md#multiple). For Context Agents, `reme-record` explains the note editing rules and the file system protects YAML headers and `SUMMARY.md`.

### Prompt conditions

A bracketed tag selects a line for the model. Rendering removes the tag. The tools enforce permissions separately. Task instructions supply the target path and queries use the authorized scope.

| Template | Conditions | Meaning |
| --- | --- | --- |
| manage_reminder | `[sender]`, `[recipient]` | Senders list, add and cancel. Recipients list and mark read |
| read_inbox | `[harness]` | How to read all transcript segments, inspect images and cite key evidence |
| read_inbox | `[message]` | Each item contains the message, with fields specific to its source |

The agent’s inbox selects exactly one input format, `[harness]` or `[message]`. Both use [`read_inbox`](./context_agent.md#inbox) with `{}`. In task instructions, `{path}` expands to the target overview path.

## Configure the system prompt and tools

Configure ordinary agents’ prompts and tools under `components.agent_wrapper.<name>`. Omit `base_system_prompt` to use the localized default. A string replaces the entire default. This agent can only call the ReMe `version` tool.

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: codex
      model: ${LLM_MODEL_NAME:-qwen4-35b-a3b}
      base_system_prompt: Report the service version in one sentence.
      job_tools: [version]
      native_tools: false
```

Context Agents start a fresh session for each batch with `components.context_agent.<name>.job_tools` and native tools disabled. They inherit `system_prompt` from `reme/components/context_agent/base.yaml` independently of the wrapper’s `base_system_prompt`. A subclass can replace the role in [its own YAML](./plugins/domain_context_agent.md).

Even if a shared wrapper enables `native_tools` for ordinary sessions, Context Agents use only the ReMe tools authorized for their batch. `reme-fs-mcp` covers direct tool calls without a separate `/mcp` connection. AgentScope registers functions, Codex registers dynamic tools and Claude Code uses an in-process MCP server.

The “Available ReMe skills” section after the role lists only the current agent's selected Skills, showing `name`, `description` and `path` in configuration order. The agent runs `cat <path>` in ReMe Shell to read the full `SKILL.md` when needed. The task template supplies the user message. Editing `TASK.md` leaves the system prompt unchanged.

Stable prompts and tool definitions help reuse the KV cache. The `reply`, `reply_stream` and `create_session` methods reject per-call overrides. ReMe checks current tool permissions on every turn and stores no extra configuration snapshot. AgentScope and Claude Code build requests from the current configuration. Codex retains the original system prompt on resume and fork. Start a new session if the ReMe tool definitions have changed or if you need to toggle native tools on a live empty thread.

## Verify the active preset

Run `reme help` in a second terminal. With `file_system`, look for `shell`, `python` and `list_context`. With `default`, look for `manage_agent` as well. A service allowlist can narrow the visible commands.

- To connect multiple checkouts, [map their working directories](./project_memory.md).
- To check whether an agent is busy, [inspect its status](./manage_agent.md#status). To verify what it recorded, [look up the session ID](./context.md#list-context).
- For missing commands or empty results, [check the service and permissions](./troubleshooting.md).
