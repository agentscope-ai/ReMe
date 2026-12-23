# Troubleshooting

Narrow the problem down to one step. If yesterday’s note disappears from search, try `cat` first. If it opens, check filters and indexes. Otherwise, check the service and storage location. Leave the workspace, indexes and installation intact while investigating.

| Symptom | Start here |
| --- | --- |
| Connection refused, port busy or invalid token | [Connection and authentication](#connection) |
| The container runs but the host cannot connect | [Container and ports](#docker) |
| Workspace appears empty after restart | [Workspace and storage](#workspace) |
| Search missed a known note | [Compare source and index](#search-check) |
| Chat logs exist but summaries are missing | [Capture and processing](#session) |
| A reminder is marked read but never arrived | [Check receipts](#delivery) |

<a id="connection"></a>

## Can the client reach ReMe?

```bash
reme find_reme
reme health_check
reme version
reme help
```

For a custom port, pass the same `port=2444` to each service call. Check that the client has the matching `REME_API_TOKEN` if authentication is enabled. Only one process can own a workspace. Stop the previous service before restarting with a different preset.

- `reme health_check` returns `healthy` when all components have started. On `unhealthy`, run `reme health_check cli_json=true` and look for `is_started=false` under `metadata.health.components`. MCP returns the status alone.
- `reme version` shows the connected server's version. If the version is unchanged after an upgrade, check the port and the running service process.
- `reme help` lists one visible job per line. `cmd:string*` marks a required string and `limit:integer=5` shows a default of 5. Check the [tool description](https://reme.agentscope.io/en/prompts#tool/search) for rules about combining parameters.

If `list_context` is missing, check the [preset](./configuration.md). It is available with both `file_system` and `default`. A service job allowlist can restrict it further.

If a command works from the CLI but is missing from MCP, check [job visibility and transport](./runtime.md). The private `read_inbox` belongs to an agent batch. Local file transfers require an approved directory.

### How do I check a different port?

For a server started with `service.port=2444`, specify `port=2444` on all three calls. `find_reme` discovers local instances. Probe a container or remote host through its actual endpoint.

```bash
reme health_check port=2444 cli_json=true
reme version port=2444
reme help port=2444
```

| Message | What to do |
| --- | --- |
| `reme already running` | Another ReMe instance owns the address. It keeps its current config. Stop it before switching settings. |
| `port 2333 occupied` | Identify the owner. Choose another port and workspace for a second instance. Leave unfamiliar processes alone. |
| Refused or timed out | Probe from the service host first. If that fails, inspect startup logs. If only remote calls fail, check the listener, published port and network. |
| HTTP 401 | The service answered. Check the client’s token. Restart any client or MCP bridge still using an older environment. |
| Version works but writes fail | Check [Job exposure, path grants and read-only mode](./runtime.md). A token change alone cannot grant write access. |

## Works inside Docker but fails on the host {#docker}

Keep the [deployment example](./deployment.md#docker-compose) environment variables and run these from the checkout root. For a restart loop, skip the second command and inspect logs.

```bash
docker compose --env-file "$REME_ENV_FILE" ps
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme
```

- For `127.0.0.1:2444->2333/tcp`, use 2444 on the host and 2333 inside the container. Other machines cannot connect directly by default.
- If the internal probe works but the host gets 401, check the client token. Exporting a variable on the host does not update a running container.
- For `/data` failures, check the host directory, mount and `REME_UID` and `REME_GID`. Limit access to the directories the service needs.

## The engine reports missing capabilities at startup

Check the imported module, version and features in the Python environment that starts the service.

```bash
python -c "import reme_engine as e; print(e.__file__, e.__version__, e.engine_info().supported_features)"
```

File computation requires `file_computation` and `resolved_limits`. Session capture also needs `file_watching`. If the version matches but features are missing, check for another installation on the import path. Follow the [installation guide](./installation.md) in a clean environment to get the pinned engine, then restart.

## Why does the workspace look empty after restart? {#workspace}

1. Check the server’s startup directory. Starting in a repo yesterday and at home today creates two different default `.reme` locations. The client’s `pwd` cannot reveal the server’s directory.
2. Check the [original storage settings](./file_system.md). Match the SQLite instance name, the Docker host path mounted at `/data`, or the SSH or SFTP host, account and remote directory.
3. Stop the misconfigured service and restart with the correct settings. If both locations received writes, [back up both](./backup.md#archive) before combining them.

<a id="search-check"></a>

## I can read a file but cannot find it

Use the [demo note](./quick_start.md#notes) to compare a direct read, a text match and a ranked search.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout
```

| Observation | Next check |
| --- | --- |
| Direct read fails | Verify the service workspace, path spelling and read grants. A client path and a service URI can point to different machines. |
| `healthy` but keyword search reports `Index rebuilding` | Run `reme health_check show_metadata=true`. If `health.components.keyword_index.default.index_ready=false`, use `grep` on the source and retry the search once the index is ready. |
| Exact text matches but search is empty | Check the indexed Markdown roots and wait for the refresh. Inspect service logs if the index still lags. |
| A write conflicts | Reopen the latest version, reconcile and retry. Verify earlier edits before replaying a multi-file script. |
| A link is missing | Confirm that the note has a relative Markdown link to an indexed file. Plain text line numbers are not links. |

If `grep` finds `timeout`, limit search to that project. Tuesday’s note says `timed out`, so try `accepted` to rule out wording differences. Captured files under `resource/` fall outside the default note index.

```bash
reme search query=accepted path=remefs://project/mailer
reme health_check cli_json=true
```

<a id="session"></a>

## My session has no overview yet

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_agent action=list_projects
```

1. **No session.** Verify the [watcher directory and file pattern](./connector.md). New watchers begin at the end of the log. Finish a new turn after startup.
2. **No summary yet.** Check `enabled`, `has_pending` and `running` for `auto_memory`. A successful batch can leave no file when nothing merits recording. For repeated failures, check the model and logs without sharing transcripts or credentials.
3. **No project.** Compare the working directory recorded by the harness with the [project roots](./project_memory.md). The deepest match wins. A mapped project can exist before its first overview.
4. **Only a hand-written note.** Read it directly or use `reme search`. The session list includes only accessible, nonempty summaries.

**Session summary present but project empty?** Each project becomes eligible at five inputs or one hour for its oldest input by default. Check that the conversation’s working directory was bound. The log directory serves a different purpose. See [project checks](./project_memory.md#verify).

**Missing `manage_agent`?** The `file_system` preset can read existing summaries but does not process new conversations. [Configure a model and start the context service](./quick_start_context.md).

<a id="delivery"></a>

## A reminder did not reach me

Check `reme manage_reminder action=list status=pending`. A note can be useful without requiring an alert. Check the sending agent's task and recipient. If the message is pending, inspect the [personal assistant that delivers it](./reminder.md).

Replace `NOTICE_ID` with the actual identifier. The default list shows pending items. Look up read and cancelled items by ID or status.

```bash
reme manage_reminder action=list notice_id=NOTICE_ID
```

`agent_read_at` records agent handling. `delivered_at` records channel delivery. `user_read_at` records a user read. If the latter two are empty, check whether a notification channel is connected and whether it supplies [receipts](./reminder.md).

## Reporting a problem {#report}

Still stuck? [Report an issue](https://github.com/agentscope-ai/ReMe/issues) with `reme version`, the preset, a sanitized reproduction and the expected and actual results.

Include a minimal command, local or container setup, storage type and the first unexpected result. Substitute example names and paths. Keep the workspace, `.env`, tokens and private conversations out of reports.
