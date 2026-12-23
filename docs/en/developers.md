# Developer overview

To search notes or organize existing chats, check [built-in options](#choose). To add a command, read a new format or connect a store, [choose an extension](#extensions).

## Pick a development path {#route}

| Goal | Steps | Where to stop |
| --- | --- | --- |
| Understand an installed plugin | [Run Auto Finance offline](./plugins/index.md) → [read the manifest](./plugins/manifest.md) | Look for `auto-finance` in the agent list. Market feeds and models can wait |
| Add a command | [Build a mail lookup Job and Step](./plugins/job_step.md) → [test and package](./plugins/testing.md) | For local use, verify the CLI response. Skip session capture and storage backends |
| Process your own data | [Choose one extension](#extensions) → verify one input → [package it](./plugins/testing.md) | Start with your own example. For a multi-component workflow, see how [Auto Finance](./plugins/auto-finance.md) turns events into reminders |
| Contribute to ReMe | [Project README](../../README.md) → [trace a command](#trace) → [contribution guide](../../CONTRIBUTING.md) | For docs alone, follow the documentation checks and skip plugin development |

## Check what already works {#choose}

To record the cause of a timeout, ask the assistant to write a note. To include the cause, impact and next step every time, give it a set of instructions. Both options work without a plugin.

| Goal | Start here |
| --- | --- |
| Let Codex or Claude Code find and edit notes | [Connect your agent](./quick_start_agent.md) with the `reme-cli` Skill |
| Query a project summary from an app | Use [HTTP](./http_api.md) or an [MCP client](./mcp.md) |
| Record an owner for future incidents | [Edit a project task](./manage_agent.md#task) or write a shared [Skill](./skill_config.md) |
| Build memory from Codex or Claude Code logs | [Choose approved directories](./connector.md#start) and check a real conversation |

## When to build a plugin {#extensions}

A plugin can add support for an unfamiliar format or an operation the existing tools cannot perform. It is a separately installed Python package that declares what it provides and how to run it.

![Read a new chat log format or build memory from business events](../figure/reme5/plugins.svg)

| Problem | What to build | First working result |
| --- | --- | --- |
| An in-house coding client writes a different log format | [Add a Harness Connector](./plugins/harness_connector.md) to translate logs into turns | Append a turn and restart. IDs `m1` through `m4` appear once each |
| A service reports a duplicate delivery | [Build a domain Context Agent](./plugins/domain_context_agent.md) to decide when to alert | Process the event twice and find one reminder |
| Notes live in an internal store | [Connect a read-only backend](./plugins/storage_backend.md) | Shell and Python agree and writes are denied |
| Several clients need delivery status | [Define a Job and Step](./plugins/job_step.md) for one shared command | ID 42 returns `accepted` and ID 43 returns `delivered` |

The first two cases look similar. **Conversation logs** tell you what the user said and when the assistant finished. **Business events** may just say “Delivery of message 42 failed.” The first needs turn boundaries. The second needs a way to recognize updates to the same incident.

## Trace one command through the code {#trace}

[Start the file service](./installation.md#start) and run these commands in another terminal. No model or sample files are required.

```bash
reme help job=shell
reme shell cmd="echo hello"
```

The first command lists parameters for `shell`. The second prints `hello`. Trace it through these four places to see where a change belongs.

| Question | Where to look |
| --- | --- |
| Where does the command go? | The [CLI entry point](../../reme/reme.py) dispatches it and the [client](../../reme/services/cli/remote.py) contacts the service |
| What schedules the work? | Find `jobs.shell` in the [preset](../../reme/builtin/config/file_system.yaml). A Job lists the steps for one task |
| Which step handles `cmd`? | Follow `fs_shell_step` to the [Shell step](../../reme/steps/file_system/execution.py) for access checks and execution |
| Which file system does it use? | `file_system: default` names `components.file_system.default` in the same preset. [Dependency resolution](../../reme/core/dependencies.py) locates that instance |

Switching from local files to SQLite takes a [configuration change](./file_system.md). A previously unsupported store needs its own read and write implementation. Either way, clients can keep using `shell`.

## Adapt an example to your project {#next}

Each extension example stands alone. Use a separate directory outside the checkout for each one and keep the same Python environment. Stop any demo using the default port before starting another.

For example, a lookup command is enough to check delivery status. For proactive duplicate alerts, add an event source and a domain agent. Consider a watcher or storage backend only if you also need conversation logs or a document store.
