# Troubleshooting

Start with the first failing step. If search misses a note, open it directly before checking the index. Keep the workspace intact.

| Symptom | Start here |
| --- | --- |
| `engine_dependency` at startup | [Check engine capabilities](#engine) |
| Connection refused, port busy or invalid token | [Connection and authentication](#connection) |
| The container runs but the host cannot connect | [Container and ports](#docker) |
| Workspace appears empty after restart | [Workspace and storage](#workspace) |
| Search missed a known note | [Compare source and index](#search-check) |
| Chat logs exist but summaries are missing | [Capture and processing](#session) |
| A reminder is marked read but never arrived | [Check receipts](#delivery) |

<a id="connection"></a>

## Can the client reach ReMe?

Run these commands from the launch directory. The first checks the local daemon for this workspace. If you specified a workspace at startup, reuse that setting, for example `reme daemon status workspace.root=.reme-shell-demo/second`. The remaining commands query the service your client connects to.

```bash
reme daemon status
reme health_check --json
reme version
reme help
```

- Check the daemon’s `url` and compare its `worker_id` with `answer.worker_id` from the health check. A match confirms the client reached that worker. The worker is ready when `answer.ready` is `true`.
- If `state` is `failed`, check the service log. The default path is `.reme/logs/<instance>/app.log`. Replace `<instance>` with the name from `reme daemon status`. When you set `workspace.root`, the log directory follows the workspace by default.
- For missing commands, check the [preset](./configuration.md) and [job visibility](./runtime.md). CLI and MCP can expose different jobs.

### How do I check a different port?

For a service started with `service.port=2444`, check the connection with `reme health_check --url http://127.0.0.1:2444`. To use that address for subsequent client commands, run `export REME_URL=http://127.0.0.1:2444` in terminal 2.

| Message | What to do |
| --- | --- |
| `ERROR already_running` | This workspace already has an active instance with that name. Changing only the port still conflicts. Reuse the service or choose another workspace and port for a second one. |
| `ERROR daemon_unavailable` | No daemon was found for this workspace. Check the launch directory, `workspace.root` and instance name. For remote services, check the connection with `--url`. |
| `address already in use` in the log | The port is busy. Check which process owns it, stop the failed launch and retry on an available port. |
| Refused or timed out | Probe from the service host first. If that fails, inspect startup logs. If only remote calls fail, check the listener, published port and network. |
| HTTP 401 | The service answered. Check the client’s token. Restart any client still using an older environment. |
| Version works but writes fail | Check [the Job’s `expose` setting, path grants and read-only mode](./runtime.md). A token change alone cannot grant write access. |

## Works inside Docker but fails on the host {#docker}

Follow the [deployment checks](./deployment.md#docker-compose) for `ps`, the in-container `health_check` and recent logs.

- With `127.0.0.1:2444->2333/tcp`, use port 2444 on the host and 2333 inside. Other machines cannot connect directly.
- For a host-side 401, check `REME_TOKEN` on both sides. Changing a host variable leaves a running container unchanged.
- For `/data` errors, check the mount, `REME_UID` and `REME_GID`.

## The engine reports missing capabilities at startup {#engine}

Check the imported module, version and features in the Python environment that starts the service.

```bash
python -c "import reme_engine as e; print(e.__file__, e.__version__, e.engine_info().supported_features)"
```

The [file computation driver](../../reme/plugins/file_system/components/file_system/engine.py) checks configured operations and the features `file_computation`, `resolved_limits`, `search_only_matching` and `jq_slurp`. Check the import path even if the version matches. [Install the pinned engine](./installation.md) in a clean environment, then run the [minimal stream example](./native_engine.md#head).

## Why does the workspace look empty after restart? {#workspace}

1. Check the server’s startup directory. Starting in a repo yesterday and at home today creates two different default `.reme` locations. The client’s `pwd` cannot reveal the server’s directory.
2. Check the [original storage settings](./file_system.md). Match the SQLite instance name, the Docker host path mounted at `/data`, or the SSH or SFTP host, account and remote directory.
3. Stop the misconfigured service and restart with the correct settings. If both locations received writes, compare the changed files before combining them.

<a id="search-check"></a>

## I can read a file but cannot find it

Use the [demo notes](./quick_start.md#notes) to compare a direct read, a literal match and a project search.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout path=remefs://project/mailer
```

| Symptom | Next check |
| --- | --- |
| `cat` fails | Check workspace, path and read access |
| `grep` misses | Check spelling. Tuesday says `timed out`, so try `accepted` |
| `Index rebuilding` | Read source files with `grep` during the rebuild |
| Only `grep` finds it | Check [coverage and refresh](./memory_search.md#refresh). Session copies in `resource/` are outside default note search |
| Missing reference | Check for a [Markdown link](./memory_search.md#links) to an indexed file |
| Write conflict | Check `changed_paths`, reread the files, merge edits and retry only unfinished changes |

<a id="session"></a>

## My session has no overview yet

`file-system` can read existing summaries. [Start the context service](./quick_start_context.md#start) to process new conversations.

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_project action=list
```

1. **No new input.** Check the [log root](./connector.md#check) and finish a new turn after startup.
2. **Logs without a summary.** Check `auto_memory` [status](./manage_agent.md#status) and [model errors](./model_config.md). A successful run may find nothing worth saving. [Search handwritten notes](./memory_search.md) directly.
3. **Session summary only.** Check the working directory at conversation time, bindings and waiting conditions in the [project checklist](./project_memory.md#verify).

<a id="delivery"></a>

## A reminder did not reach me

Replace `NOTICE_ID` with the [inbox](./reminder.md#review) ID. Lookup by ID includes read and cancelled reminders.

```bash
reme reminder_inbox action=list notice_id=NOTICE_ID
```

`read` means the agent handled the reminder. Check the client channel and [delivery and user-read receipts](./reminder.md#receipts) to confirm what reached the user.

## Reporting a problem {#report}

Include server version, preset, environment, storage, minimal commands, expected and actual results in a [GitHub issue](https://github.com/agentscope-ai/ReMe/issues). Replace real names and paths. Omit the workspace, `.env`, tokens and private conversations.
