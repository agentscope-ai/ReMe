---
title: CLI Reference
description: Start ReMe, call Jobs from the command line, and set short commands with service.cli_aliases.
---

# CLI Reference

Use `reme ACTION key=value ...`. The action can be a Job name or a configured alias.

## Call a service

Start the service in one terminal and leave it running.

```bash
reme start config=default
```

In a second terminal, write a note, find its source line, and read the file back.

```bash
reme write path=remefs://daily/plan.md content="TODO publish docs"
reme shell cmd="rg -n TODO remefs://daily"
reme read path=remefs://daily/plan.md
```

`reme help` shows the available Jobs and their CLI aliases. `reme list` returns HTTP routes or MCP tool descriptions for the active connection. `reme find_reme` reports the running service address and process ID.

## CLI aliases {#cli-aliases}

CLI commands and HTTP paths use Job names. The table shows default MCP names. Use the exact name the host provides.

| Job | CLI command | HTTP path | MCP tool |
| --- | --- | --- | --- |
| `read` | `reme read` | `/read` | `reme_read` |
| `write` | `reme write` | `/write` | `reme_write` |
| `edit` | `reme edit` | `/edit` | `reme_edit` |
| `apply_patch` | `reme apply_patch` | `/apply_patch` | `reme_apply_patch` |
| `view_image` | `reme view_image` | `/view_image` | `reme_view_image` |
| `shell` | `reme shell` | `/shell` | `reme_shell` |
| `python` | `reme python` | `/python` | `reme_python` |
| `upload` | `reme upload` | `/upload` | `reme_upload` |
| `download` | `reme download` | `/download` | `reme_download` |
| `search` | `reme search` | `/search` | `reme_search` |

Transfers take `local_path` and `remefs_path`. Add `host=… port=…` for a remote CLI target. For MCP transfers, run [`reme mcp`](../services.md#file-transfers) on the agent machine.

To add shortcuts for search and Python, save this as `custom.yaml`. Put the command on the left and the [Job name](./jobs.md) on the right.

```yaml
extends: default
service:
  cli_aliases:
    recall: search
    py: python
```

Stop the previous service and run `reme start config=custom.yaml` in the first terminal. The second terminal discovers the running configuration.

```bash
reme recall query="publish docs" limit=5
reme py code='print(2 + 3)'
```

- Multiple aliases can point to one Job. Overriding a key preserves the other inherited aliases.
- Map each alias directly to a Job. Existing Job names and built-in commands such as `start`, `plugins`, `find_reme`, `mcp`, `list`, `upload`, and `download` are reserved. Use `reme upload` and `reme download` for file transfers.
- Use Job names in the `service.jobs` allowlist, for example `[read, shell]`. Aliases apply only to the CLI. The target Job determines permissions, arguments, and results.

## Arguments and configuration

Use dots for nested overrides. Argument names accept an optional `-` or `--` prefix. Pass arrays and objects as JSON.

```bash
reme start config=studio service.port=8181 service.cli_aliases.recall=search
```

`reme version backend=mcp` uses the HTTP instance’s embedded MCP listener, including its port and `mcp_path`. Set `transport=sse` for a separate SSE listener.

In another terminal, inspect the service information provided by the `studio` preset.

```bash
reme service_info fields='["workspace_dir","jobs"]'
```

The CLI uses the running service configuration when available and falls back to local configuration. The client consumes `backend`, `transport`, `host`, `port`, `timeout`, `command`, `args`, and `show_metadata`. For a shell or Python execution time limit, use `execution_timeout`.

## Run a Job once

`reme start job=<job-name>` starts the application locally, runs one Job, and exits. Use the name of an enabled Job, including a private one. This skips service discovery and opens no port. Use commands such as `reme version` to call the running service.

```bash
reme start config=default job=read path=remefs://daily/plan.md
```

## Manage plugins

`reme plugins` manages local packages. See [Plugin Management](../plugin_management.md) for details.

```bash
reme plugins list
reme plugins show auto-fin
reme plugins validate auto-fin
reme plugins install plugins/auto-fin
reme plugins uninstall auto-fin
```
