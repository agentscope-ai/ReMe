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

## Pass multiline text on standard input {#stdin}

For short commands, keep using `cmd="..."`. In Bash, you can omit the body argument and use a quoted heredoc, a pipe, or file redirection to preserve variables, quotes, and indentation. The CLI fills one argument based on the resolved Job name.

| Command | Argument from stdin | Example using a local file |
| --- | --- | --- |
| `reme write` | `content` | `reme write path=remefs://daily/steps.md < steps.md` |
| `reme shell` | `cmd` | `reme shell < script.sh` |
| `reme python` | `code` | `reme python < script.py` |
| `reme apply_patch` | `patch` | `reme apply_patch < changes.patch` |

Create a note, find its task with both the shell and Python, then mark it done. Quote the opening delimiter as in `<<'EOF'` so that ReMe Shell expands `$f`. Put each closing delimiter alone at the start of a line.

```bash
reme write path=remefs://daily/steps.md <<'NOTE'
# Plan
TODO Publish docs
NOTE

reme shell <<'EOF'
for f in remefs://daily/*.md; do
    rg 'TODO' "$f" | head -5
done
EOF

reme python execution_timeout=10 <<'PY'
for line in reme.read("remefs://daily/steps.md").content.splitlines():
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/steps.md
@@
-TODO Publish docs
+DONE Publish docs
*** End Patch
PATCH
```

- An explicit body argument takes precedence. With `reme shell cmd="cat"` the CLI ignores stdin, so the host pipe never reaches `cat`. Only send trusted programs to `shell` and `python`.
- The CLI reads UTF-8 through EOF and preserves whitespace, including the final newline. To omit that newline, use `printf '%s' 'text' | reme write path=remefs://daily/raw.txt`. Empty stdin fails. To write an empty file, pass `content=''`.
- The CLI accepts up to 32 MiB on stdin. Server limits still apply. If the body is missing at an interactive terminal, the CLI immediately shows usage.
- Standard input works with [CLI aliases](#cli-aliases) and one-shot calls such as `reme start job=python < script.py`. One-shot calls take the original Job name. For direct MCP or HTTP calls, keep passing the text in the corresponding string field.

## CLI aliases {#cli-aliases}

CLI commands and HTTP paths use Job names. The table shows default MCP names. Use the exact name the host provides.

| Job | CLI command | HTTP path | MCP tool |
| --- | --- | --- | --- |
| `read` | `reme read` | `/read` | Off by default |
| `write` | `reme write` | `/write` | Off by default |
| `edit` | `reme edit` | `/edit` | Off by default |
| `apply_patch` | `reme apply_patch` | `/apply_patch` | `reme_apply_patch` |
| `view_image` | `reme view_image` | `/view_image` | `reme_view_image` |
| `shell` | `reme shell` | `/shell` | `reme_shell` |
| `python` | `reme python` | `/python` | `reme_python` |
| `upload` | `reme upload` | `/upload` | `reme_upload` |
| `download` | `reme download` | `/download` | `reme_download` |
| `search` | `reme search` | `/search` | `reme_search` |

The default CLI uses HTTP. Over MCP, use `reme_shell` to read text and `reme_apply_patch` to change files. For version checks or exact match counts, call the Python methods through `reme_python`.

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
- Use Job names in the `service.jobs` allowlist, for example `[shell, apply_patch]`. Aliases apply only to the CLI. The target Job determines permissions, arguments, and results.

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
