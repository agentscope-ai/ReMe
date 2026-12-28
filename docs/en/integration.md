# CLI

Use `reme` to send commands to a running service. You can work directly in the terminal after installation. To let an assistant use the same commands, [install the `reme-cli` skill](./quick_start_agent.md#skill) in its client.

<a id="tasks"></a><a id="choose"></a>
[Find a guide by task](./guide.md#tasks) or [compare CLI, MCP and HTTP](./guide.md#choose) queries for the same summary.

## Check the connection

Keep the [file service](./installation.md#start) running. Run these commands in terminal 2. The first command checks the daemon for the current workspace.

```bash
reme daemon status
reme health_check
reme help name=shell
reme shell cmd="echo hello"
```

Look for `"ready": true`, then check the description and parameters returned by `reme help name=shell`. The last command prints `hello`, confirming that the service ran the command. Run `reme help` for all available jobs.

If several services are running, specify the host and port on each call. For an authenticated service, set the matching [`REME_TOKEN`](./runtime.md#token) in the client environment first.

```bash
reme health_check --url http://127.0.0.1:2333
reme version --url http://127.0.0.1:2333
```

## Pass arguments

The word after `reme` names the job. Follow it with `name=value` arguments. Quote text containing spaces, pipes or wildcards so your shell passes it as a single argument.

```bash
reme list_context type=project project_name=mailer
reme shell cmd='echo "Keep one retry" | grep retry'
```

The first command asks for the mail project’s decision. An empty `project.items` is normal before anyone writes a project summary. The second processes text directly and prints `Keep one retry`.

## Send a multiline script {#stdin}

Copy the whole block, including the final `SH`. Quoting the opening `'SH'` leaves `$note` for ReMe’s shell to expand.

```bash
reme shell <<'SH'
note="Keep one retry"
echo "$note" | grep retry
SH
```

For an existing local script, use `<`. The examples are independent. Substitute your own filenames and review the changes before applying a patch.

```bash
reme python < script.py
reme apply_patch < changes.patch
```

[Standard input](../../reme/app/services/cli/commands.py) fills a missing argument only. It supplies `cmd` for `shell`, `code` for `python`, `patch` for `apply_patch` and `task` for `manage_agent action=update_task` or `manage_project action=update_task`. Input must be nonempty UTF-8 text up to 32 MiB. Individual tools also enforce their own execution limits.

## Check success in a script

```bash
reme shell cmd="echo hello" --json
```

The default output is `hello`. Over the default HTTP connection, `--json` prints the full response. Check `success` and `answer` first. For Shell, inspect `exit_code`, `stderr` and `truncated` under `metadata.reme_shell`.

The [CLI](../../reme/app/services/cli/output.py) also sets the process exit status. For example, `grep` returns `1` for no matches and `2` for a missing file. **Both set `success` to `false`.** Keep the JSON on failure and check the [Shell diagnostics](./shell.md#exit) to distinguish these outcomes. A connection failure can produce only standard error.

Pass `--stream` to request [SSE](./http_api.md#stream). Intermediate events go to standard error. The `done` event contains the final response. For Python see the [embedded example](./runtime.md).

## Upload and download files {#file-transfers}

In a demo workspace, choose an unused destination. This example creates a local temporary directory, writes a note, uploads it and compares the downloaded copy.

```bash
dir=$(mktemp -d)
dir=$(cd "$dir" && pwd -P)
printf '%s\n' 'Keep one retry' > "$dir/note.md"
reme upload local_path="$dir/note.md" remefs_path=remefs://project/cli-demo.md
reme download remefs_path=remefs://project/cli-demo.md local_path="$dir/copy.md"
diff "$dir/note.md" "$dir/copy.md"
```

`local_path` is an absolute path on the CLI machine. `remefs_path` belongs to the service workspace. Expect `files_copied=1` and `files_skipped=0` in both receipts on the first run. Identical files are skipped. Different content at an existing path is rejected by default. A successful, silent `diff` means the files match. Use `overwrite=true` only for intentional replacements.

## Run a one-off local job

```bash
reme run config=file_system workspace.root=.reme-version-check version
```

[This command](../../reme/app/services/cli/commands.py) runs `version` locally and exits. The separate workspace avoids a conflict with the running service. Use [`reme version`](../../reme/app/services/cli/commands.py) to check the running service instead.

## Other ways to connect {#http-api}

Use [MCP](./mcp.md) for tool calls or the [HTTP API](./http_api.md) from an application. With the same service and permissions, all three clients can query the same project summary.

![Three clients querying the same summary](../figure/reme5/hub.svg)
