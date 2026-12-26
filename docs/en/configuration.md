# Configuration files

Keep recurring settings in YAML and pass one-off overrides at startup. This example moves ReMe to port `2444` and switches `reme help` to Chinese.

## Pick a preset

- [`file_system`](../../reme/builtin/config/file_system.yaml) provides file operations, search and saved summaries without a model.
- [`default`](../../reme/builtin/config/default.yaml) adds session capture, automatic summaries and reminders. Choose a [model backend](./model_config.md) and review [log sources](#roots) before startup.
- [`connector`](../../reme/builtin/config/connector.yaml) extends `file_system` with optional [screen capture](#screen-capture), which is off by default. This preset runs no session watchers or Context Agents.

## Create your own configuration

Use a name such as `file_system` for a built-in preset or a path for a YAML or JSON file. Relative paths in `extends` start from the directory containing the declaring file.

Create `mailer.yaml` in the launch directory. Inherit the file service preset and specify only your changes.

```yaml
extends: file_system
language: zh
service:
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

- Use `service.port` to start a listener and `port` to connect to it. Port numbers range from 1 to 65535. Dots select nested settings. See [argument parsing](../../reme/config/arguments.py).
- When [merging settings](../../reme/config/loader.py), overriding `service.port` preserves `service.host`. Lists replace the previous list. For example, `skills: [custom/team-review]` drops both built-in skills. Supply the new backend’s settings when changing a component’s `backend`.

The application, built-in components, Jobs and Steps check configuration fields. Spelling `commands` as `comands` stops startup. Set `jobs.watch_codex.enabled=false` to turn off Codex collection. Supply the service token through `REME_API_TOKEN`.

ReMe reserves `.reme.lock` at the workspace root to prevent two services from writing to the same workspace. Choose a different top-level name for workspace directories and local storage mounts.

Set invocation defaults under the Job’s `defaults` field. For example, `jobs.search.defaults.limit=3` returns up to three files per search. Both `reme help job=search` and the MCP tool schema show that default. An explicit `limit` takes precedence. In the CLI, `null` supplies a null value and `effort=none` passes the string `none`.

To limit local file access, start the service with `'jobs.shell.allowed_paths=["project/mailer"]'`. Paths are relative to the workspace. Access requires permission from this list, the Step and the caller's grants. An empty list `[]` denies file access. Use `null` to apply no additional Job restriction.

## Where do environment values come from?

Put one setting per line in `.env`, such as `LLM_MODEL_NAME=your-model-name`. Use `${LLM_MODEL_NAME}` in YAML to read it or `${LLM_MODEL_NAME:-fallback}` to supply a value when undefined. Names must match the configuration.

[ReMe](../../reme/config/environment.py) uses the first `.env` found in the working directory or up to five parent directories. Exported shell variables take precedence. Restart after edits and keep secrets out of source control.

## Choose session directories {#roots}

The full service captures new Codex and Claude Code conversations by default. **OpenClaw and Hermes are off by default.** To enable both alongside the default sources, save this configuration as `watchers.yaml`. To add just one, remove the other source’s line.

```yaml
extends: default
jobs:
  watch_openclaw: {enabled: true}
  watch_hermes: {enabled: true}
```

```bash
reme start config=watchers.yaml
```

Changing a directory leaves the capture settings unchanged. See [Capture sessions](./connector.md#sqlite) to choose directories, enable capture with startup flags or disable the default sources. Startup flags override environment variables. The workspace stores reading progress.

## Enable screen capture {#screen-capture}

Install [`reme-ai[core]`](./installation.md#start) and obtain screen recording permission before running this command. Selecting `config=connector` alone leaves capture off.

```bash
reme start config=connector jobs.capture_screen.enabled=true
```

The service checks each display every five minutes. To stop capture, restart the service without `jobs.capture_screen.enabled=true`. Retention still applies to saved screenshots. See [Screenshot storage and deduplication](./data_collection.md#screen-capture).

## Set retention periods {#retention}

While the service is running, `cleanup_resources` runs daily at 03:00. Override a default at startup, for example with `reme start config=connector components.resource_store.screenshots.ttl_days=1`. Use a positive integer for days or `null` to disable that expiry check.

| Preset | Setting | Default days |
| --- | --- | --- |
| `default` | `components.resource_store.harness.session_ttl_days` | 90 |
| `default` | `components.resource_store.harness.image_ttl_days` | 7 |
| `connector` | `components.resource_store.screenshots.ttl_days` | 3 |

When separate image expiry is disabled, session images still [expire with their transcript](./connector.md#retention).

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

Omitting `commands` inherits the parent setting. With `commands: []`, the standalone `reme python` job can still perform calculations. Shell treats `python` and `python3` as one permission. To disable Python entirely, see the [read-only example](./runtime.md#reader).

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

List `grep` and `rg` separately.

### Tool descriptions and language

`language` selects the descriptions used by CLI help, MCP and agents. Names and parameters stay the same. Both `zh-CN` and `ZH_cn` select `description_zh`, falling back to `description` if the translation is missing or empty. A single-step job can use its [step description and parameters](../../reme/steps/context_agent/manage.yaml). Override the corresponding field on the job to customize it.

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

Set `cwd` to choose the working directory for native tools. It defaults to the workspace root. Relative paths start there, and absolute paths select a directory on the host.

[Background agents](./context_agent.md) start a new session per batch with `components.context_agent.<name>.job_tools` and native tools disabled. They use their own [`system_prompt`](../../reme/components/context_agent/base.yaml), independent of the wrapper’s `base_system_prompt`. The [task](./manage_agent.md#task) becomes a separate user message.

`reply`, `reply_stream` and `create_session` reject per-call prompt and tool overrides. Codex keeps the original system prompt when resuming or forking a session. Start a fresh session to verify changes.

Configure `output_schema` on `agent_wrapper` to set the default response format. To override it for one call, pass a JSON Schema dictionary or Pydantic model class as `output_schema` to `reply()` or `reply_stream()`. Pass `output_schema=None` to disable structured output for that call.

After session cleanup, the wrapper emits one `reply_end` with the final [`AgentOutcome`](../../reme/schema/agent_reply.py) in `chunk`. `reply_end.event` is `end`. The status must be `completed`, `failed`, `interrupted` or `waiting`. Both `status` and `session_id` must match the outcome. Read any error from `reply_end.chunk.error`.

`reply()` uses `collect_reply()` to add the ordered `events` list and return an `AgentReply`. Only the optional transport marker `DONE` may follow `reply_end`. If present, it stays in `events`. If you pass a callback to `collect_reply(stream, on_chunk)`, it runs after the event and any final outcome have been saved. Edits in the callback leave the collected reply unchanged.

When the provider reports token usage, `total_tokens` is the sum of `input_tokens` and `output_tokens`.

For Codex, `reply_end.status` is the final ReMe status. If the model returns invalid JSON for `output_schema`, it is `failed` even when `reply_end.metadata.native.payload.turn.status` is `completed`.

Codex stores each original notification once in `metadata.native`, even when it produces several stream chunks. Each `usage` event replaces the previous snapshot for that turn. Read the current turn’s counts from `chunk` and the original thread totals from `metadata.native.payload.tokenUsage.total`.

If a Claude Code SDK message produces several chunks, only its first chunk carries the complete message in `metadata.native`. Read per-model usage, permission denials, deferred tool requests and the API error status from `reply["raw"]`.

Claude Code sends token counts as an object in the `chunk` field of each `usage` event. An explicit zero is preserved. If the final result reports neither input nor output tokens, `reply["usage"]` is `None` and there is no final `usage` event.

When AgentScope reaches its iteration limit, ReMe reports one failure in `reply_end`. Read `reply_end.metadata.native.finished_reason` for the SDK reason.

Each AgentScope `usage` event reports one model call in `chunk` and preserves the original event in `metadata.native`. With `output_schema`, AgentScope makes one extra model call after a successful reply. Its result is in `reply["raw"]["structured_response"]`. A content filter on that call sets the final status to `failed`. The total in `reply["usage"]` includes both stages when both report usage.

AgentScope wrappers share sessions in a workspace. Each state file has a 256 MiB limit by default. Set `components.agent_wrapper.default.session_max_bytes` in bytes and use the same value for all wrappers sharing the directory. If a save exceeds the limit, the turn reports a failure with the reply content and leaves the last saved state intact.

## Verify the active preset

[`reme help`](../../reme/steps/system/help.py) lists jobs available on the running service. Use `reme help port=2555` for the temporary port above. For missing jobs, check [service permissions](./runtime.md).
