# Developer overview

For an existing agent, check the [integration options](#choose). To add a log format, event source, storage backend or command, choose a [plugin example](#extensions).

Use `from reme import ReMe` for the file system and context layer. To build an application with its own CLI, plugins and credentials, start with `from reme.app import Application` and the [FlowLLM guide](https://flowllm-ai.github.io/flowllm/).

## Pick a development path {#route}

| Goal | Start here | Verify |
| --- | --- | --- |
| Understand an existing plugin | [Run the example](./plugins/index.md) → [Read its manifest](./plugins/manifest.md) | Find `auto-finance` in the agent list |
| Extend ReMe | [Choose an example](#extensions) → [Test and package](./plugins/testing.md) | Load and run it in a fresh environment |
| Connect several components | [Auto Finance](./plugins/auto-finance.md) | Trace an event into memory and the reminder inbox |
| Contribute upstream | [Project README](../../README.md) → [Trace a call](#trace) → [Contributing](../../CONTRIBUTING.md) | Run the relevant checks |

## Where does a change belong? {#ownership}

| What changes? | Owner |
| --- | --- |
| All applications need the same behavior | [`reme.app`](../../reme/app/__init__.py) ships with `reme-ai`. It can run with no ReMe plugins and imports no ReMe application code. |
| ReMe needs workspace directories or its own protocol output | [`reme.core`](../../reme/core/application.py) assembles ReMe. Its [component base](../../reme/core/component.py) adds `workspace_dirs` and `agent_root` to `reme.app.BaseComponent`. |
| One feature needs a new backend, Step or Task | Keep its code and resources beside the plugin’s [manifest](./plugins/manifest.md). Put a helper used by one backend inside that backend’s package. |
| Only the choice of plugins or their settings changes | Select a [preset](./configuration.md) or override it in your own YAML file. |

## Check what already works {#choose}

| Goal | Start here |
| --- | --- |
| Let Codex or Claude Code find and edit notes | [Connect your agent](./quick_start_agent.md) with the `reme-cli` Skill |
| Query a project summary from an app | Use [HTTP](./http_api.md) or an [MCP client](./mcp.md) |
| Record an owner for future incidents | [Edit a project task](./manage_agent.md#task) or write a shared [Skill](./skill_config.md) |
| Build memory from Codex, Claude Code, OpenClaw or Hermes sessions | [Choose approved directories](./connector.md#start). OpenClaw and Hermes are off by default. [Enable each source](./connector.md#sqlite) as needed. |

## When to build a plugin {#extensions}

The ReMe package includes built-in plugins. Other Python packages can declare their own `reme.plugins` entries. Choose by input and expected result.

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
reme help name=shell
reme shell cmd="echo hello"
```

| Question | Where to look |
| --- | --- |
| Where does the command go? | The [CLI entry point](../../reme/__main__.py) dispatches it and the [client](../../reme/app/services/cli/commands.py) contacts the service |
| What schedules the work? | Find `defaults.jobs.shell` in the [preset](../../reme/plugins/file_system/plugin.yaml). A Job lists the steps for one task |
| Which step handles `cmd`? | Follow `fs_shell_step` to the [Shell step](../../reme/plugins/file_system/steps/execution.py) for access checks and execution |
| Which file system does it use? | The [file step](../../reme/plugins/file_system/steps/base.py) declares a `Ref`. Since `shell` omits the instance name, [dependency resolution](../../reme/app/core/dependencies.py) selects `components.file_system.file-system.default` |

To use SQLite, [change the storage configuration](./file_system.md). Clients still call `shell`.

## Import data types {#schemas}

The [host](../../reme/core/schema/__init__.py) provides paths, errors and image previews without loading plugins. The [File System](../../reme/plugins/file_system/schema/__init__.py) defines storage, document, link, graph and file tool contracts. Plugins using those contracts declare `file-system` in their manifest dependencies.

```python
from reme.core.schema import BackendPath, FileSystemError, RemePath, ViewImageResult
from reme.plugins.file_system.schema import FileNode, FileStat, ShellRequest, TraverseGraph
```

## Prepare a development environment {#next}

Use Python 3.11+ and run this command at the [repository root](https://github.com/agentscope-ai/ReMe/tree/main/).

```bash
pip install -e ".[core,dev,python]"
```

Examples use Bash or Zsh. Installation and validation run package code, so use trusted sources.

Use a separate directory outside the repository for each example and reuse your development environment. Stop any service on the same port before switching. Verify one small input, replace the fixture with your source, then check replays, permissions and retries.
