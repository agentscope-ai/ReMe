---
title: Quick Start
description: Start ReMe and use reme shell and reme apply_patch from the CLI to inspect, search, and change notes.
---

# Quick Start

Write a release task, find the source line with a shell command, and mark it done. This example runs without a model or API key.

## Installation

Install ReMe in a fresh Python environment.

```bash
python -m pip install reme-ai
```

| Install command | Included features |
| --- | --- |
| `pip install reme-ai` | `file_system` preset, CLI, HTTP, MCP, file operations, search, local and SQLite storage without AgentScope |
| `pip install "reme-ai[core]"` | Adds the default Context Layer, AgentScope, Codex, Claude, SSH, SFTP, web search and area lookups |
| `pip install "reme-ai[core,dev]"` | Adds development and test tools |
| `pip install "reme-ai[core,studio]"` | Full backend and Studio frontend for `reme start config=studio` |

The `studio` extra supplies only frontend assets. The `dev` extra supplies development and test tools.

For a source checkout, install a Rust toolchain and run this command at the repository root to build the local engine and install the Python package.

```bash
python -m pip install ./rust -e .
```

## Start the service

Start the service in one terminal and leave it running. The default address is `127.0.0.1:2333`. If the port is busy, add `service.port=8181` to the command.

```bash
reme start config=file_system workspace_dir=.reme-quickstart
```

To process local sessions automatically, review the [preset and model settings](./configuration.md) before running `reme start`.

Use the same Python environment in a second terminal. The CLI connects over HTTP by default. No MCP setup is required.

```bash
reme health_check
reme help
```

`reme help` shows the available commands. Set your own shortcuts in [`service.cli_aliases`](./reference/cli.md#cli-aliases).

## Write and search

`remefs://` is the root of the ReMe file system. With local storage, the note lives at `.reme-quickstart/daily/release.md`. Use relative paths in patch headers. Start with an empty workspace because `Add File` overwrites existing files.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/release.md
+TODO publish docs
*** End Patch
PATCH
reme shell cmd="rg -n TODO remefs://daily"
```

The shell searches the files directly and returns the path, line number, and source text.

```text
remefs://daily/release.md:1:TODO publish docs
```

Use [`reme search`](./memory_search.md) to find related notes across files. Allow a moment for the index to update.

```bash
reme search query="publish docs" path=remefs://daily
```

## Edit and verify

Mark the task done, then read back the first line.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/release.md
@@
-TODO publish docs
+DONE publish docs
*** End Patch
PATCH
reme shell cmd="sed -n '1p' remefs://daily/release.md"
```

The first line now reads `DONE publish docs`. If the same text occurs in several places, include surrounding lines in the patch to identify the intended change.

## Give your agent CLI access

In the same environment, ask your agent to run `reme help` and then `reme shell cmd="cat remefs://daily/release.md"`. Share the [ReMe skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme/SKILL.md) with your agent. See the [CLI reference](./reference/cli.md) for more examples.

For clients that only support tool calls, use [MCP](./services.md#mcp). The read command above maps to `reme_shell` with `{"cmd":"cat remefs://daily/release.md"}`.
