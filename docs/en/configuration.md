# Configuration files

Start with a file service to verify your YAML. Add models, collectors and permissions as needed. Check the plan with `reme config check` and review schedules, visible interfaces and [setting sources](../../app/src/config/plan.py) with `reme config explain` before startup.

## Create your own configuration

Use a name such as `default_as` for a built-in preset or a file path such as `mailer.yaml` or `./mailer.json`. A bare `mailer.json` is treated as a preset name. Relative paths in `extends` start from the directory containing the declaring file.

Create `mailer.yaml` in the launch directory. Select the file system plugin and set the port and language.

```yaml
plugins:
  - file-system
language: zh
service:
  port: 2444
```

Start it in terminal one. The demo uses a separate workspace to keep your regular notes untouched.

```bash
reme config check config=mailer.yaml
reme config explain config=mailer.yaml --path service.port
reme start config=mailer.yaml workspace.root=.reme-mailer
```

The second command should report `mailer.yaml` under `source`. That file supplies the port. Once the service starts, connect to the port in terminal two. Expect `"ready": true`, then a Chinese description of `shell`. Command and parameter names stay in English.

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

When [merging settings](../../app/src/config/loader.py), overriding `service.port` preserves `service.host`. Ordinary lists replace the previous list. Only `plugins` combines across YAML files. For example, `skills: [custom/team-review]` drops both built-in skills. Supply the new backend’s settings when changing a component’s `backend`.

The application, built-in components, Jobs and Steps check configuration fields. Spelling `commands` as `comands` stops startup.

Use short names in configuration. For example, `jobs.watch_codex.enabled=false` turns off the Codex collector. Refer to the agent instance as `auto_memory` and select its implementation with `backend: memory`. Names must be unique within each type in an application. Different component types can each have an instance called `default`.

Set invocation defaults under the Job’s `defaults` field. For example, `jobs.search.defaults.limit=3` returns up to three files per search. Both `reme help name=search` and the MCP tool schema show that default. An explicit `limit` takes precedence. In the CLI, `null` supplies a null value and `effort=none` passes the string `none`.

To limit file access, follow the [read-only example](./runtime.md#reader).

[`reme help`](../../app/src/steps/system/help.py) lists jobs available on the running service. Use `reme help --url http://127.0.0.1:2555` for the temporary port above. For missing jobs, check [service permissions](./runtime.md).

## Combine presets and plugins {#presets}

Choose a built-in preset by [model backend](./model_config.md). `reme start` uses `default`. Both `default_as` and `default_cc` extend it, remove the Codex service and replace the agent backend. All three presets collect local Codex and Claude Code sessions for the session, project and global memory agents. Remy receives reminders. [Screen capture](#screen-capture) is off. Review [log sources](#roots) before starting. Run `reme config explain config=default_as` to inspect a plan without starting it.

To use the [plugins](./architecture.md#layers) directly, omit `config=` and pass an explicit list. This skips all three presets.

- `reme start 'plugins=["file-system"]'` provides file operations, indexes and saved summaries without a model.
- `reme start 'plugins=["context"]'` also registers Context implementations. It starts no collectors or agents.
- `reme start 'plugins=[]'` loads only the framework.

Plugin lists in YAML combine in order. An explicit CLI list replaces the selection. To run an installed domain agent alongside the built-in agents, use `extends: default` and add the plugin to your file. See [plugin precedence](./plugins/manifest.md#priority).

## Local runs and supervised services {#framework-jobs}

Select `file-system` for a file service. The startup command determines which built-in jobs the framework loads. Plugin jobs are counted separately.

- **Run locally** with `reme run 'plugins=["file-system"]' version`. The framework loads 3 information jobs and 3 management jobs from [`default.yaml`](../../app/src/builtin/config/default.yaml). Regular Python embedding loads the same 6 jobs.
- **Start a service** with `reme start 'plugins=["file-system"]'`. The framework automatically loads [`managed.yaml`](../../app/src/builtin/config/managed.yaml) as well, adding `manage_service` and `manage_task` for a total of 8 jobs. The worker passes the client through `Application(daemon_client=...)` and closes it on shutdown. Both management jobs use that client directly. No `components` entry is needed.

Of the built-in jobs, only `version`, `help` and `health_check` are available to CLI, HTTP and MCP clients by default. All built-in management jobs use [`expose: false`](./runtime.md#verify). Both `reme config check` and `reme config explain` use the service configuration without starting the service.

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

Under `components.<type>.<instance>`, `backend` selects the implementation, `settings` configures that instance and `refs` names its dependencies. This example adds SQLite storage named `notes` and uses it for the plugin’s default file system. Existing local notes stay in place and require a separate import.

```yaml
plugins:
  - file-system
components:
  storage:
    notes:
      backend: sqlite
  file_system:
    default:
      refs:
        storage: notes
```

Here, `default` is the name of the file system instance to update. You can also [change the model for a single agent](./model_config.md#per-agent).

## Where do environment values come from?

Put one setting per line in `.env`, such as `LLM_MODEL_NAME=your-model-name`. Use `${LLM_MODEL_NAME}` in YAML to read it or `${LLM_MODEL_NAME:-fallback}` to supply a value when undefined. Names must match the configuration.

The CLI reads the launch directory’s `.env`, applies the inherited process environment, then applies the optional `--env-file`. The last value wins. A [worker restart](./http_api.md#restart) rereads the selected YAML and reuses the last successful environment unless you supply a complete replacement for the editable variables in `env`. To pick up changes to `.env`, stop the service and start it again. See [authentication](./runtime.md#token) for `REME_TOKEN`.

## Choose session capture sources {#roots}

The full service captures new Codex and Claude Code conversations by default. **OpenClaw and Hermes are off by default.** To enable both alongside the default sources, save this configuration as `watchers.yaml`. To add just one, remove the other source’s line.

```yaml
extends: default
jobs:
  watch_openclaw:
    enabled: true
  watch_hermes:
    enabled: true
```

```bash
reme start config=watchers.yaml
```

Changing a directory leaves the capture settings unchanged. See [Capture sessions](./connector.md#sqlite) to choose directories, enable capture with startup flags or disable the default sources. Startup flags override environment variables. The workspace stores reading progress.

## Enable screen capture {#screen-capture}

Install [`reme-ai[core]`](./installation.md#install) and grant screen recording permission. Stop any ReMe service using the same workspace or port before running this command. Screen capture is off in all three presets. The command below also starts the memory agents and [session collectors](#roots).

```bash
reme start config=default jobs.capture_screen.enabled=true
```

The service checks each display every five minutes. To stop capture, restart the service without `jobs.capture_screen.enabled=true`. Retention still applies to saved screenshots. See [Screenshot storage and deduplication](./data_collection.md#screen-capture).

For screenshots alone, copy [default.yaml](../../reme/builtin/config/default.yaml) to `screen.yaml`. Keep only `plugins: [context]`, the `screenshots` entries under `components.resource_store` and `components.connector`, and the `capture_screen` and `cleanup_screenshots` entries under both `jobs` and `schedules`. Enable the capture Job in this file. Run `reme config explain config=screen.yaml` to verify the plan before starting `reme start config=screen.yaml`.

## Set retention periods {#retention}

All three presets run `cleanup_resources` for session data and `cleanup_screenshots` for screen captures. Both schedules run daily at 03:00 UTC. Changing `timezone` leaves the schedules in UTC.

Override a default at startup, for example with `reme start config=default components.resource_store.screenshots.settings.ttl_days=1`. Use a positive integer for days or `null` to disable that expiry check.

| Data | Setting | Default days |
| --- | --- | --- |
| Session copies | `components.resource_store.harness.settings.session_ttl_days` | 90 |
| Session images | `components.resource_store.harness.settings.image_ttl_days` | 7 |
| Screenshots | `components.resource_store.screenshots.settings.ttl_days` | 3 |

Session copies expire on schedule even when an agent has pending work. When separate image expiry is disabled, session images still [expire with their transcript](./connector.md#retention).

## Configure skills {#skills}

For an external assistant, see [Connect your agent](./quick_start_agent.md). To teach background agents your team’s rules, see [Skill configuration](./skill_config.md). For command restrictions, see [Services and permissions](./runtime.md).

## Advanced settings

### Limit Shell and Python commands {#commands}

Set `commands` once on the file system to share an allowlist across Shell and Python. This example allows both to use `cat`, `grep` and `rg`. It also lets Shell run scripts with `python -c`.

```yaml
plugins:
  - file-system
components:
  file_system:
    default:
      settings:
        commands:
          - cat
          - grep
          - rg
          - python
```

Omitting `commands` keeps the file system’s current command list. With `commands: []`, the standalone `reme python` job can still perform calculations. Shell treats `python` and `python3` as one permission. To disable Python entirely, see the [read-only example](./runtime.md#reader).

To limit Python to reading and searching the project directory, append this block to the same file. Shell retains the commands listed above.

```yaml
jobs:
  python:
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

Compare templates and rendered descriptions in the [prompt explorer](https://reme.agentscope.io/en/prompts). `read_inbox` selects a format by [inbox type](./context_agent.md#inbox). Tools check permissions independently.

## Configure the system prompt and tools

<a id="session-owner"></a><a id="read-a-reply"></a>

For ordinary agents, set `base_system_prompt` and `job_tools` under `components.agent_wrapper.<name>.settings`. Memory agents declare their own `settings.job_tools` and select a backend through `refs.agent_wrapper`. See [AgentWrapper](./agent_wrapper.md#role) for examples, [session ownership](./agent_wrapper.md#session-owner) and [reply handling](./agent_wrapper.md#reply).
