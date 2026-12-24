# CLI

If your assistant can run terminal commands, start with the CLI. Keep ReMe running and [install the `reme-cli` skill](./quick_start_agent.md#skill) in your harness. Your assistant can then choose commands for the task and run them through Bash or another terminal tool.

## Find a task in the manual {#tasks}

| Goal | Start here | Check the result |
| --- | --- | --- |
| Save a project convention | [Connect your agent](./quick_start_agent.md) and ask again in a new session | Check the wording and the saved path |
| Save a note and find it later | [Choose a workspace](./file_system.md) → [write a note](./memory_files.md) → [search](./memory_search.md) | Open the match and find the original sentence |
| Deduplicate tasks across many notes | Find the lines in [Shell](./shell.md), then group them by text in [Python](./python.md) | Trace each task to its files |
| Summarize real conversations | [Set up a model](./model_config.md) → [choose session folders](./connector.md#start) → [query summaries](./context.md#recent) | Trace the latest decision back to the conversation |
| Share a decision across sessions | [Bind the project](./project_memory.md#bind) and [check progress](./manage_agent.md#status) | Find the new decision in the [project summary](./project_memory.md#verify) |
| Move to another machine | [Test a restore](./backup.md) before [deployment](./deployment.md) | Read a saved note and check access permissions |

For a failed command, start with [troubleshooting](./troubleshooting.md). For parameters, see the [Job API](./reference/jobs.md).

## Choose a client {#choose}

Suppose three clients need the current `mailer` decision. Start the service once, then choose the row that matches your client.

| Client | Request the same summary | Check the result |
| --- | --- | --- |
| Terminal | `reme list_context type=project project_name=mailer` | Look for `project.items` in the output |
| [MCP client](./mcp.md) | Ask it to call `reme_list_context` with `{"type":"project","project_name":"mailer"}` | Open the tool call and verify the summary and path |
| [Your application](./http_api.md) | POST the same JSON body to `/list_context` | Check `success`, then `answer.project.items` |

A fresh workspace has no project summaries. An empty list is expected. The `echo hello` check below works without notes.

## Check the connection

After [installing ReMe](./installation.md), start the file service in terminal one or keep your existing service running. These checks need no model or notes.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

Activate the same Python environment in terminal two and run these commands.

```bash
reme health_check
reme help job=shell
reme shell cmd="echo hello"
```

Look for `healthy`, then the service’s description and parameters for `shell`. The last command prints `hello`, confirming that the service ran the command. Run `reme help` for all available jobs.

The default address is `127.0.0.1:2333`. If you have several services, specify the address on each call. For an authenticated service, set the matching [`REME_API_TOKEN`](./runtime.md#token) in the client environment first.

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

Normally you see just `hello`. With `cli_json=true`, ordinary jobs print the full JSON response. Check `success` and `answer` first. For Shell, inspect `exit_code`, `stderr` and `truncated` under `metadata.reme_shell`.

The [CLI](../../reme/services/cli/output.py) still exits with a nonzero status on failure. Handle that branch even in JSON mode. See [HTTP API](./http_api.md#response) for a missing-file example.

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

`local_path` is an absolute path on the CLI machine. `remefs_path` belongs to the service workspace. Check `files_copied` and `files_skipped` in each receipt. A successful, silent `diff` means the contents match. Use `overwrite=true` only for intentional replacements.

## Run a one-off local job

```bash
reme start config=file_system job=version workspace_dir=.reme-version-check
```

[This command](../../reme/services/cli/local.py) runs `version` locally and exits. The separate workspace avoids a conflict with the running service. Use [`reme version`](../../reme/services/cli/remote.py) to check the running service instead.

## Other ways to connect {#http-api}

Use [MCP](./mcp.md) for tool calls or the [HTTP API](./http_api.md) from an application. With the same service and permissions, all three clients can query the same project summary.

![Three clients querying the same summary](../figure/reme5/hub.svg)
