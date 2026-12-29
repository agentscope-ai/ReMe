# Developer overview

For an existing agent, check the [integration options](#choose). To add a log format, event source, storage backend or command, choose a [plugin example](#extensions).

Use `from reme import ReMe` to [embed ReMe in Python](./embedding.md). To build an application with its own CLI, plugins and credentials, install `reme-app` and import `Application` from `reme_app`. For the FlowLLM API see the [FlowLLM guide](https://flowllm-ai.github.io/flowllm/).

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
| Model events, session recovery or tool grants | See [AgentWrapper sessions and replies](./agent_wrapper.md) for shared contracts and backend behavior. |
| The application needs bidirectional messages or a custom URL | Declare [HTTP and WebSocket routes](./routes.md) on `Application`. Call a Job for each business operation. |
| All applications need the same behavior | [`reme_app`](../../app/src/__init__.py) is distributed as `reme-app`. It runs independently of the ReMe application, plugins and Rust engine. |
| ReMe needs a new workspace directory | Define it in [WorkspaceDirectories](../../reme/core/workspace/directories.py). ReMe’s [component base](../../reme/core/application/component.py) exposes these settings through `workspace_dirs`. |
| ReMe needs to change tool access or output | [ReMe](../../reme/core/application/host.py) binds each tool to the [current permissions](../../reme/core/tools/binding.py). The CLI, MCP and native agent tools share [result formatting](../../reme/core/services/output.py). |
| Local mounts need to coordinate writes | Each [LocalStorage](../../reme/plugins/file_system/components/storage/local.py) in a component graph references the same `LocalWorkspace` through `Ref`. The graph manages its lifetime automatically. |
| Context needs another Skill catalog | Define the shared interface in [components/skill_catalog/base.py](../../reme/plugins/context/components/skill_catalog/base.py). Add a subclass alongside the [local backend](../../reme/plugins/context/components/skill_catalog/local.py) and list its module in [plugin.yaml](../../reme/plugins/context/plugin.yaml). |
| One feature needs a new backend, Step or Task | Keep its code and resources beside the plugin’s [manifest](./plugins/manifest.md). Put a helper used by one backend inside that backend’s package. |
| Only the choice of plugins or their settings changes | Select a [preset](./configuration.md) or override it in your own YAML file. |
| Change tokenization, ranking or a streaming operation | Follow [Rust engine and Python bindings](./native_engine.md). Verify the computation with native tests and the caller with the matching wheel. |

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

Follow [one Shell request](./architecture.md#request) from the manifest to the Step, component and storage. For an incorrect result, isolate the [application framework](../../app/README.md), [file access](./memory_fs.md) or [Rust byte processing](./native_engine.md#source).

## Import data types {#schemas}

The [host](../../reme/core/schema/__init__.py) provides paths, errors and image previews without loading plugins. The [File System](../../reme/plugins/file_system/schema/__init__.py) defines storage, document, link, graph and file tool contracts. Plugins using those contracts declare `file-system` in their manifest dependencies.

```python
from reme.core.schema import BackendPath, FileSystemError, RemePath, ViewImageResult
from reme.plugins.file_system.schema import FileNode, FileStat, ShellRequest, TraverseGraph
```

## Prepare a development environment {#next}

Use Python 3.11+ and run this command at the [repository root](https://github.com/agentscope-ai/ReMe/tree/main/).

```bash
pip install -e ".[core,dev]"
```

Examples use Bash or Zsh. Installation and validation run package code, so use trusted sources.

Use a separate directory outside the repository for each example and reuse your development environment. Stop any service on the same port before switching. Verify one small input, replace the fixture with your source, then check replays, permissions and retries.
