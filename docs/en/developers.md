# Developer overview

For an existing agent, check the [integration options](#choose). To add a log format, event source, storage backend or command, choose a [plugin example](#extensions).

## Pick a development path {#route}

| Goal | Start here | Verify |
| --- | --- | --- |
| Understand an existing plugin | [Run the example](./plugins/index.md) → [Read its manifest](./plugins/manifest.md) | Find `auto-finance` in the agent list |
| Extend ReMe | [Choose an example](#extensions) → [Test and package](./plugins/testing.md) | Load and run it in a fresh environment |
| Connect several components | [Auto Finance](./plugins/auto-finance.md) | Trace an event into memory and the reminder inbox |
| Contribute upstream | [Project README](../../README.md) → [Trace a call](#trace) → [Contributing](../../CONTRIBUTING.md) | Run the relevant checks |

## Check what already works {#choose}

| Goal | Start here |
| --- | --- |
| Let Codex or Claude Code find and edit notes | [Connect your agent](./quick_start_agent.md) with the `reme-cli` Skill |
| Query a project summary from an app | Use [HTTP](./http_api.md) or an [MCP client](./mcp.md) |
| Record an owner for future incidents | [Edit a project task](./manage_agent.md#task) or write a shared [Skill](./skill_config.md) |
| Build memory from Codex or Claude Code logs | [Choose approved directories](./connector.md#start) and check a real conversation |

## When to build a plugin {#extensions}

A plugin is a separately installed Python package. Choose by input and expected result.

![Read a new chat log format or build memory from business events](../figure/reme5/plugins.svg)

| Problem | What to build | First working result |
| --- | --- | --- |
| An in-house coding client writes a different log format | [Add a Harness Connector](./plugins/harness_connector.md) to translate logs into turns | Append a turn and restart. IDs `m1` through `m4` appear once each |
| A service reports a duplicate delivery | [Build a domain Context Agent](./plugins/domain_context_agent.md) to decide when to alert | Process the event twice and find one reminder |
| Notes live in an internal store | [Connect a read-only backend](./plugins/storage_backend.md) | Shell and Python agree and writes are denied |
| Several clients need delivery status | [Define a Job and Step](./plugins/job_step.md) for one shared command | ID 42 returns `accepted` and ID 43 returns `delivered` |

For **conversation logs**, identify when a turn ends. For **business events**, identify what changed since the previous delivery.

## Trace one command through the code {#trace}

[Start the file service](./installation.md#start). In terminal two, inspect the parameters and run a command that prints `hello`.

```bash
reme help job=shell
reme shell cmd="echo hello"
```

| Question | Where to look |
| --- | --- |
| Where does the command go? | The [CLI entry point](../../reme/reme.py) dispatches it and the [client](../../reme/services/cli/remote.py) contacts the service |
| What schedules the work? | Find `jobs.shell` in the [preset](../../reme/builtin/config/file_system.yaml). A Job lists the steps for one task |
| Which step handles `cmd`? | Follow `fs_shell_step` to the [Shell step](../../reme/steps/file_system/execution.py) for access checks and execution |
| Which file system does it use? | The [file step](../../reme/steps/file_system/_base.py) declares a `Ref`. Since `shell` omits the instance name, [dependency resolution](../../reme/core/dependencies.py) selects `components.file_system.default` |

To use SQLite, [change the storage configuration](./file_system.md). Clients still call `shell`.

## Prepare a development environment {#next}

At the [ReMe repository](https://github.com/agentscope-ai/ReMe/tree/main/) root, create an environment with Python 3.11 or later. If you already have one for this checkout, activate it instead.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core,dev]"
```

Examples use Bash or Zsh. Installation and validation run package code, so use trusted sources. Activate the same environment in each terminal.

Use a separate directory outside the repository for each example and reuse your development environment. Stop any service on the same port before switching. Verify one small input, replace the fixture with your source, then check replays, permissions and retries.
