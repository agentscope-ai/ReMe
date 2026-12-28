# Configuration files

Keep recurring settings in YAML and pass one-off overrides at startup. This example moves ReMe to port `2444` and switches `reme help` to Chinese.

## Pick a preset

- [`file_system`](../../reme/builtin/config/file_system.yaml) provides file operations, search and saved summaries without a model.
- [`default`](../../reme/builtin/config/default.yaml) adds session capture, automatic summaries and reminders. Choose a [model backend](./model_config.md) and review [log sources](#roots) before startup.
- [`connector`](../../reme/builtin/config/connector.yaml) depends on `file-system` through `context` and offers optional [screen capture](#screen-capture), which is off by default. This preset runs no session watchers or Context Agents.

`reme start` selects `file-system`, `auto-memory`, `auto-dream` and `auto-project`. Their dependencies bring in `context`, `context-agent` and `connector-harness` for seven [built-in plugins](./architecture.md#layers) in total. The preset name `file_system` uses an underscore. The plugin name `file-system` uses a hyphen.

YAML plugin lists combine in order. An explicit CLI list replaces the selection. For example, after installing and configuring `auto-finance` separately, `reme start 'plugins=["auto-finance"]'` loads only that plugin, `context-agent`, `context` and `file-system`. It collects no local sessions. To keep the default features too, add `auto-finance` to a YAML file that extends `default`. See [plugin precedence](./plugins/manifest.md#priority).

## Set the workspace and session summary directory {#workspace}

For one run, use `reme start workspace.root=./notes workspace.session_dir=daily`. To reuse the settings, save this as `notes.yaml`. Before starting, [check the capture sources](#roots) and [configure the model](./model_config.md).

```yaml
extends: default
workspace:
  root: ./notes
  session_dir: daily
language: zh
timezone: Asia/Shanghai
```

```bash
reme config check config=notes.yaml
reme config explain config=notes.yaml --path workspace.session_dir
reme start config=notes.yaml
```

With local storage, a summary lands at `notes/daily/codex/<session_id>/SUMMARY.md`. File tools use `remefs://daily/codex/<session_id>/SUMMARY.md`. Query it with `reme list_context type=session`. The name `daily` still gives you one summary per session. Changing directories leaves existing files in place. Stop the service and start it with the new configuration.

Python accepts the same fields, for example `ReMe(config="default", workspace={"root": "./notes", "session_dir": "daily"}, language="zh", timezone="Asia/Shanghai")`.

| What to change | Settings and defaults |
| --- | --- |
| Workspace, logs and daemon | `workspace.root` defaults to `.reme`. `workspace.state_root` follows the root. Explicit relative paths resolve from the launch directory. `workspace.instance` defaults to `reme-<hostname>` |
| Notes and resources | Under `workspace`, `session_dir`, `project_dir`, `global_dir`, `plugin_dir` and `resource_dir` default to `session`, `project`, `global`, `plugin` and `resource` respectively |
| Runtime data | `workspace.agent_dir` defaults to `reme_agents`, `workspace.storage_dir` to `storage` and `workspace.index_dir` to `indexes` |
| Language and time | `language` defaults to `en` and also accepts `zh`. `timezone` defaults to `Asia/Shanghai`. Use `null` for the host zone. Each schedule has its own `timezone`, default UTC |
| Permissions and agent environment | `allowed_paths` accepts only ReMeFS URIs, e.g. `["remefs://project/team"]`. The default `null` adds no restriction. An empty list denies access. `allow_host_python` defaults to `false`. Review [execution permissions](./python_engine.md) first. `environment` defaults to `{}` and provides shared agent variables. `timezone` sets `TZ` |

To use a default path, omit the corresponding `workspace.root` or `workspace.state_root` field or set it to `null`. Empty strings fail validation. Run `reme daemon status config=notes.yaml` and `reme daemon stop config=notes.yaml` to manage that instance. Repeat any startup overrides for `root`, `state_root` and `instance`.

Each `*_dir` is relative to the workspace. Choose separate directories without nesting one inside another. ReMe reserves `agents/`, `skills/`, `location/` and `tasks/`. It also reserves the `daemon/` and `logs/` directories under `workspace.state_root` when they are inside the workspace. `workspace.session_dir` selects the output directory. Each [connector](./connector.md) uses its own `settings.root` to find source conversations.

## Switch storage backends {#storage}

Under `components.<type>.<instance>`, `backend` selects the implementation, `settings` configures that instance and `refs` selects its dependencies. This example adds SQLite storage named `notes` and points the preset file system at it. Existing local notes stay in place and require a separate import.

```yaml
extends: file_system
components:
  storage:
    notes:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: notes
```

Use the full name when overriding an existing component, such as `file-system.default`. You can also [change the model for a single agent](./model_config.md#per-agent).

## Local runs and supervised services {#framework-jobs}

`config=file_system` selects the file service. The startup command determines which built-in jobs the framework loads. Plugin jobs are counted separately.

- **Run locally** with `reme run config=file_system version`. The framework loads 3 information jobs and 3 management jobs from [`default.yaml`](../../reme/app/builtin/config/default.yaml). Regular Python embedding loads the same 6 jobs.
- **Start a service** with `reme start config=file_system`. The framework automatically loads [`managed.yaml`](../../reme/app/builtin/config/managed.yaml) as well, adding `manage_service` and `manage_task` for a total of 8 jobs. These two jobs use the daemon’s `daemon_client` to manage the worker and independent tasks.

Of the built-in jobs, only `version`, `help` and `health_check` are available to CLI, HTTP and MCP clients by default. All built-in management jobs use [`expose: false`](./runtime.md#verify). Both `reme config check` and `reme config explain` use the service configuration without starting the service.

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
reme start config=mailer.yaml workspace.root=.reme-mailer
```

Verify in terminal two. Expect `"ready": true`, then a Chinese description of `shell`. Command and parameter names stay in English.

```bash
reme health_check --url http://127.0.0.1:2444
reme help name=shell --url http://127.0.0.1:2444
```

## Override a setting for one run

Stop the demo with Ctrl+C in terminal one. Restart on port 2555 without editing the YAML. Check with `reme health_check --url http://127.0.0.1:2555` in terminal two.

```bash
reme start config=mailer.yaml workspace.root=.reme-mailer service.port=2555
```

Use `service.port` for the listener. Clients select the service with `--url` or `REME_URL`.

When [merging settings](../../reme/app/config/loader.py), overriding `service.port` preserves `service.host`. Ordinary lists replace the previous list. Only `plugins` combines across YAML files. For example, `skills: [custom/team-review]` drops both built-in skills. Supply the new backend’s settings when changing a component’s `backend`.

The application, built-in components, Jobs and Steps check configuration fields. Spelling `commands` as `comands` stops startup.

Override a plugin object by its full name. For example, turn off Codex collection with `jobs.connector-harness.watch_codex.enabled=false`. A short name defines an object owned by your application.

Set invocation defaults under the Job’s `defaults` field. For example, `jobs.file-system.search.defaults.limit=3` returns up to three files per search. Both `reme help name=search` and the MCP tool schema show that default. An explicit `limit` takes precedence. In the CLI, `null` supplies a null value and `effort=none` passes the string `none`.

To limit file access, follow the [read-only example](./runtime.md#reader).

## Where do environment values come from?

Put one setting per line in `.env`, such as `LLM_MODEL_NAME=your-model-name`. Use `${LLM_MODEL_NAME}` in YAML to read it or `${LLM_MODEL_NAME:-fallback}` to supply a value when undefined. Names must match the configuration.

The CLI reads the launch directory’s `.env`, applies the inherited process environment, then applies the optional `--env-file`. The last value wins. A [worker restart](./http_api.md#restart) keeps these resolved values and rereads the selected configuration. To pick up changes to `.env`, stop the service and start it again. See [authentication](./runtime.md#token) for `REME_TOKEN`.

## Choose session capture sources {#roots}

The full service captures new Codex and Claude Code conversations by default. **OpenClaw and Hermes are off by default.** To enable both alongside the default sources, save this configuration as `watchers.yaml`. To add just one, remove the other source’s line.

```yaml
extends: default
jobs:
  connector-harness.watch_openclaw:
    enabled: true
  connector-harness.watch_hermes:
    enabled: true
```

```bash
reme start config=watchers.yaml
```

Changing a directory leaves the capture settings unchanged. See [Capture sessions](./connector.md#sqlite) to choose directories, enable capture with startup flags or disable the default sources. Startup flags override environment variables. The workspace stores reading progress.

## Enable screen capture {#screen-capture}

Install [`reme-ai[core]`](./installation.md#install) and grant screen recording permission. Stop any ReMe service using the same workspace or port before running this command. Selecting `config=connector` alone leaves capture off.

```bash
reme start config=connector jobs.connector-screenshot.capture_screen.enabled=true
```

The service checks each display every five minutes. To stop capture, restart the service without `jobs.connector-screenshot.capture_screen.enabled=true`. Retention still applies to saved screenshots. See [Screenshot storage and deduplication](./data_collection.md#screen-capture).

## Set retention periods {#retention}

The `default` preset runs `cleanup_resources` for session data. The `connector` preset runs `cleanup_screenshots` for screen captures. Both schedules run daily at 03:00 UTC. Changing `timezone` leaves the schedules in UTC.

Override a default at startup, for example with `reme start config=connector components.resource_store.connector-screenshot.screenshots.settings.ttl_days=1`. Use a positive integer for days or `null` to disable that expiry check.

| Preset | Setting | Default days |
| --- | --- | --- |
| `default` | `components.resource_store.connector-harness.harness.settings.session_ttl_days` | 90 |
| `default` | `components.resource_store.connector-harness.harness.settings.image_ttl_days` | 7 |
| `connector` | `components.resource_store.connector-screenshot.screenshots.settings.ttl_days` | 3 |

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
    file-system.default:
      settings:
        commands:
          - cat
          - grep
          - rg
          - python
```

Omitting `commands` inherits the parent setting. With `commands: []`, the standalone `reme python` job can still perform calculations. Shell treats `python` and `python3` as one permission. To disable Python entirely, see the [read-only example](./runtime.md#reader).

To limit Python to reading and searching the project directory, append this block to the same file. Shell retains the commands listed above.

```yaml
jobs:
  file-system.python:
    steps:
      - backend: fs_python_step
        settings:
          commands:
            - cat
            - rg
          read_paths:
            - project_dir
          write_paths: []
```

Run `print(sorted(vars(reme)))` in `reme python` to see `['cat', 'rg']`. The `fs_shell_step` also accepts `commands`. When Shell starts Python, both steps' restrictions apply. ReMe checks [paths and write access](./runtime.md) separately from the command allowlist.

List `grep` and `rg` separately.

### Tool descriptions and language

Choose `en` or `zh` with `language`. Chinese uses `description_zh` when available, falling back to `description`. Job, argument and tool names stay the same.

### Prompt conditions

A bracketed tag selects a line for the model. Rendering removes the tag. The tools enforce permissions separately. Task instructions supply the target path and queries use the authorized scope.

| Template | Conditions | Meaning |
| --- | --- | --- |
| reminder_inbox / reminder_outbox | — | Recipients review and mark read. Senders review, add and cancel. |
| read_inbox | `[harness]` | How to read all transcript segments, inspect images and cite key evidence |
| read_inbox | `[message]` | Each item contains the message, with fields specific to its source |

The agent’s inbox selects exactly one input format, `[harness]` or `[message]`. Both use [`read_inbox`](./context_agent.md#inbox) with `{}`. In task instructions, `{path}` expands to the target overview path.

## Configure the system prompt and tools

Configure ordinary agents’ prompts and tools under `components.agent_wrapper.<name>.settings`. Omit `base_system_prompt` to use the localized default. A string replaces the entire default. This agent can only call the ReMe `version` tool.

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: codex
      settings:
        model: ${LLM_MODEL_NAME:-qwen4-35b-a3b}
        base_system_prompt: Report the service version in one sentence.
        job_tools:
          - version
        native_tools: false
```

Set `cwd` to choose the working directory for native tools. It defaults to the workspace root. Relative paths start there, and absolute paths select a directory on the host.

[Background agents](./context_agent.md) start a new session per batch with `components.context_agent.<name>.settings.job_tools` and native tools disabled. They use their own [`system_prompt`](../../reme/plugins/context_agent/components/agent/base.yaml), independent of the wrapper’s `base_system_prompt`. The [task](./manage_agent.md#task) becomes a separate user message.

`reply`, `reply_stream` and `create_session` reject per-call prompt and tool overrides. Codex keeps the original system prompt when resuming or forking a session. Start a fresh session to verify changes.

Configure `output_schema` on `agent_wrapper` to set the default response format. To override it for one call, pass a JSON Schema dictionary or Pydantic model class as `output_schema` to `reply()` or `reply_stream()`. Pass `output_schema=None` to disable structured output for that call.

After session cleanup, the wrapper emits one `reply_end` with the final [`AgentOutcome`](../../reme/plugins/context_agent/schema/agent_reply.py) in `chunk`. `reply_end.event` is `end`. The status must be `completed`, `failed`, `interrupted` or `waiting`. Both `status` and `session_id` must match the outcome. Read any error from `reply_end.chunk.error`.

`reply()` uses `collect_reply()` to add the ordered `events` list and return an `AgentReply`. Only the optional transport marker `DONE` may follow `reply_end`. If present, it stays in `events`. If you pass a callback to `collect_reply(stream, on_chunk)`, it runs after the event and any final outcome have been saved. Edits in the callback leave the collected reply unchanged.

When the provider reports token usage, `total_tokens` is the sum of `input_tokens` and `output_tokens`.

For Codex, `reply_end.status` is the final ReMe status. If the model returns invalid JSON for `output_schema`, it is `failed` even when `reply_end.metadata.native.payload.turn.status` is `completed`.

Codex stores each original notification once in `metadata.native`, even when it produces several stream chunks. Each `usage` event replaces the previous snapshot for that turn. Read the current turn’s counts from `chunk` and the original thread totals from `metadata.native.payload.tokenUsage.total`.

If a Claude Code SDK message produces several chunks, only its first chunk carries the complete message in `metadata.native`. Read per-model usage, permission denials, deferred tool requests and the API error status from `reply["raw"]`.

Claude Code sends token counts as an object in the `chunk` field of each `usage` event. An explicit zero is preserved. If the final result reports neither input nor output tokens, `reply["usage"]` is `None` and there is no final `usage` event.

When AgentScope reaches its iteration limit, ReMe reports one failure in `reply_end`. Read `reply_end.metadata.native.finished_reason` for the SDK reason.

Each AgentScope `usage` event reports one model call in `chunk` and preserves the original event in `metadata.native`. With `output_schema`, AgentScope makes one extra model call after a successful reply. Its result is in `reply["raw"]["structured_response"]`. A content filter on that call sets the final status to `failed`. The total in `reply["usage"]` includes both stages when both report usage.

AgentScope wrappers share sessions in a workspace. Each state file has a 256 MiB limit by default. Set `components.agent_wrapper.context-agent.default.settings.session_max_bytes` in bytes and use the same value for all wrappers sharing the directory. If a save exceeds the limit, the turn reports a failure with the reply content and leaves the last saved state intact.

## Verify the active preset

[`reme help`](../../reme/app/steps/system/help.py) lists jobs available on the running service. Use `reme help --url http://127.0.0.1:2555` for the temporary port above. For missing jobs, check [service permissions](./runtime.md).
