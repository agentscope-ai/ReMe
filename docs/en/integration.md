# CLI

Use `reme` to send commands to a running service. You can work directly in the terminal after installation. To let an assistant use the same commands, [install the `reme-cli` skill](./quick_start_agent.md#skill) in its client.

<a id="tasks"></a><a id="choose"></a>
[Find a guide by task](./guide.md#tasks) or [compare CLI, MCP and HTTP](./guide.md#choose) queries for the same summary.

## Check the connection

Keep the [file service](./installation.md#start) running. Run these commands in terminal 2. The first command lists locally discoverable services with their host, port and process ID.

```bash
reme find_reme
reme health_check
reme help job=shell
reme shell cmd="echo hello"
```

Look for `healthy`, then check the description and parameters returned by `reme help job=shell`. The last command prints `hello`, confirming that the service ran the command. Run `reme help` for all available jobs.

If several services are running, specify the host and port on each call. For an authenticated service, set the matching [`REME_API_TOKEN`](./runtime.md#token) in the client environment first.

```bash
reme health_check host=127.0.0.1 port=2333
reme version port=2333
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

[Standard input](../../reme/services/cli/stdin.py) fills a missing argument only. It supplies `cmd` for `shell`, `code` for `python`, `patch` for `apply_patch` and `task` for `manage_agent action=update_task`. Input must be nonempty UTF-8 text up to 32 MiB. Individual tools also enforce their own execution limits.

## Check success in a script

```bash
reme shell cmd="echo hello" cli_json=true
```

The default output is `hello`. Over the default HTTP connection, `cli_json=true` prints the full response. Check `success` and `answer` first. For Shell, inspect `exit_code`, `stderr` and `truncated` under `metadata.reme_shell`.

The [CLI](../../reme/services/cli/output.py) also sets the process exit status. For example, `grep` returns `1` for no matches and `2` for a missing file. **Both set `success` to `false`.** Keep the JSON on failure and check the [Shell diagnostics](./shell.md#exit) to distinguish these outcomes. A connection failure can produce only standard error.

For a streaming Job, the [HTTP client](../../reme/components/client/http.py) reads server-sent events. Text inside an event stays intact, even when it looks like JSON. A stream that closes before `[DONE]` is incomplete. The marker ends the stream. Check the events for errors.

In Python, `client(name, **arguments)` yields text and raises `RuntimeError` if the Job reports failure. Pass the Job name positionally so arguments such as `action` reach the Job. For the complete JSON response or an event iterator, use `async with client.job_response(name, payload) as response`. Use `client.stream_chunks(name, **arguments)` only for streaming Jobs.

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
reme start config=file_system job=version workspace_dir=.reme-version-check
```

[This command](../../reme/services/cli/local.py) runs `version` locally and exits. The separate workspace avoids a conflict with the running service. Use [`reme version`](../../reme/services/cli/remote.py) to check the running service instead.

## Other ways to connect {#http-api}

Use [MCP](./mcp.md) for tool calls or the [HTTP API](./http_api.md) from an application. With the same service and permissions, all three clients can query the same project summary.

![Three clients querying the same summary](../figure/reme5/hub.svg)
