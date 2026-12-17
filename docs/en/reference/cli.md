---
title: CLI Reference
description: Start ReMe, call Jobs from the command line, and set short commands with service.cli_aliases.
---

# CLI Reference

Use `reme ACTION key=value ...`. The action can be a Job name or a configured alias.

## Call a service

Start the service in one terminal and leave it running.

```bash
reme start config=file_system
```

In a second terminal, write a note, find its source line, and read the file back.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/plan.md
+TODO publish docs
*** End Patch
PATCH
reme shell cmd="rg -n TODO remefs://daily"
reme shell cmd="cat remefs://daily/plan.md"
```

`reme help` shows the available Jobs and their CLI aliases. `reme list` returns HTTP routes or MCP tool descriptions for the active connection. `reme find_reme` reports the running service address and process ID.

## Pass multiline text on standard input {#stdin}

For short commands, keep using `cmd="..."`. In Bash, you can omit the body argument and use a quoted heredoc, a pipe, or file redirection to preserve variables, quotes, and indentation. The CLI fills one argument based on the resolved Job name.

| Command | Argument from stdin | Example using a local file |
| --- | --- | --- |
| `reme shell` | `cmd` | `reme shell < script.sh` |
| `reme python` | `code` | `reme python < script.py` |
| `reme apply_patch` | `patch` | `reme apply_patch < changes.patch` |

Create a note, find its task with both the shell and Python, then mark it done. Quote the opening delimiter as in `<<'EOF'` so that ReMe Shell expands `$note`. Put each closing delimiter alone at the start of a line.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/steps.md
+# Plan
+TODO publish docs
*** End Patch
PATCH

reme shell <<'EOF'
notes=remefs://daily
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
EOF

reme python execution_timeout=10 <<'PY'
for line in reme.cat("remefs://daily/steps.md").text.splitlines():
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/steps.md
@@
-TODO publish docs
+DONE publish docs
*** End Patch
PATCH
reme shell cmd="cat remefs://daily/steps.md"
```

- An explicit body argument takes precedence. With `reme shell cmd="cat"` the CLI ignores stdin, so the host pipe never reaches `cat`. Only send trusted programs to `shell` and `python`.
- The CLI reads UTF-8 and preserves whitespace. Empty input fails. `Add File` overwrites an existing file and adds a newline for each `+` line. To omit the final newline, run `reme shell cmd="printf '%s' 'text' > remefs://daily/raw.txt"`.
- The CLI accepts up to 32 MiB on stdin. Server limits still apply. If the body is missing at an interactive terminal, the CLI immediately shows usage.
- Standard input works with [CLI aliases](#cli-aliases) and one-shot calls such as `reme start job=python < script.py`. One-shot calls take the original Job name. For direct MCP or HTTP calls, keep passing the text in the corresponding string field.

## Combine file commands in Python {#python-files}

Continue the example above by marking the single completed task for review. Capture the version before reading. The save succeeds only if the file still has that version.

```bash
reme python <<'PY'
path = "remefs://daily/steps.md"
version = reme.stat(path).version
if not version:
    raise ValueError("File version unavailable")
text = reme.cat(path).text
if text.count("DONE ") != 1:
    raise ValueError("Expected one completed task")
updated = reme.sed("s/DONE /REVIEW /", stdin=text).text
reme.tee(path, stdin=updated, expected_version=version)
print(reme.tail(path, n=1).text, end="")
PY
```

- Use `reme.head(path, n=3).text` for the first three lines or `reme.sed("2,4p", path, quiet=True).text` for lines 2–4. `sed` produces output without changing the file. For contextual edits use `reme.apply_patch(patch)`.
- `.text` returns complete UTF-8 text and raises on failure or truncation. For bytes, inspect `.truncated` before using `.stdout`. Use `reme.read_bytes()` and `reme.write_bytes()` for raw binary files.
- `reme.tee(path, stdin=text)` overwrites by default. Set `append=True` to append. Use `create_only=True` alone to protect existing files. ReMe Shell supports `tee`, `tee -a`, `tee --create-only` and `tee --expected-version VERSION`. Reread on version conflicts. A truncated echo can still mean a complete write.
- See [how to restrict methods and directories](../configuration.md#python-files).

## CLI aliases {#cli-aliases}

CLI commands and HTTP paths use Job names. The table shows default MCP names. Use the exact name the host provides.

| Job | CLI command | HTTP path | MCP tool |
| --- | --- | --- | --- |
| `apply_patch` | `reme apply_patch` | `/apply_patch` | `reme_apply_patch` |
| `view_image` | `reme view_image` | `/view_image` | `reme_view_image` |
| `shell` | `reme shell` | `/shell` | `reme_shell` |
| `python` | `reme python` | `/python` | `reme_python` |
| `upload` | `reme upload` | `/upload` | `reme_upload` |
| `download` | `reme download` | `/download` | `reme_download` |
| `search` | `reme search` | `/search` | `reme_search` |

The CLI uses HTTP by default. Use `reme shell` for text I/O and `reme apply_patch` to create, change and delete files. See the [Python example](#python-files) for multi-step edits with version checks.

Transfers take `local_path` and `remefs_path`. Add `host=… port=…` for a remote CLI target. For MCP transfers, run [`reme mcp`](../services.md#file-transfers) on the agent machine.

To add shortcuts for search and Python, save this as `custom.yaml`. Put the command on the left and the [Job name](./jobs.md) on the right.

```yaml
extends: file_system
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
reme start config=file_system job=shell cmd="cat remefs://daily/plan.md"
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
