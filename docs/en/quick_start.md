---
title: Quick Start
description: Start ReMe, write and update a note from the CLI, and read the same file over HTTP or MCP.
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
| `pip install reme-ai` | Default service, CLI, HTTP, MCP, file operations, search, local and SQLite storage without AgentScope |
| `pip install "reme-ai[core]"` | Adds AgentScope, Codex, Claude, SSH, SFTP, web search and area lookups |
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
reme start config=default workspace_dir=.reme-quickstart
```

Use the same Python environment in a second terminal.

```bash
reme health_check
reme help
```

`reme help` shows the available commands. Set your own shortcuts in [`service.cli_aliases`](./reference/cli.md#cli-aliases).

## Write and search

`remefs://` is the root of the ReMe file system. With the default local storage, the note below lives at `.reme-quickstart/daily/release.md`.

```bash
reme write path=remefs://daily/release.md content="TODO publish docs"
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
reme edit path=remefs://daily/release.md old=TODO new=DONE
reme read path=remefs://daily/release.md start_line=1 end_line=1
```

The `content` field now contains `DONE publish docs`. By default, `reme write` creates a new file. Use a fresh filename to repeat the exercise.

## Read over HTTP or MCP

The CLI command `reme read` calls the `read` Job. With the default port, you can call that Job directly over HTTP.

```bash
curl -s http://127.0.0.1:2333/read \
  -H 'Content-Type: application/json' \
  -d '{"path":"remefs://daily/release.md"}'
```

Connect your agent's MCP client to `http://127.0.0.1:2333/mcp`. Read the same note with `reme_shell` and `{"cmd":"cat remefs://daily/release.md"}`. Use [`reme_apply_patch`](./services.md#file-operations) to change text.
To transfer local files or directories, use [local stdio or the CLI](./services.md#file-transfers).

See the [CLI Reference](./reference/cli.md), [Services and Deployment](./services.md#mcp), and [Configuration](./configuration.md) for more examples.
