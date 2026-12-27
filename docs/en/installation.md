# Install and run ReMe

## Terminal 1 · Install and start the file service {#start}

On Linux or macOS, open two terminals using the same Python 3.11+ environment. Run these commands in an empty directory. The file service needs no model or API key. If it’s already running, [check the connection](#verify). On Windows, [connect to a running service or run a single job locally](./runtime.md).

```bash
pip install "reme-ai[core,python]>=0.5"
reme start config=file_system
```

Leave terminal 1 running. Even if you only see the ReMe logo, you can check the connection in terminal 2. The service listens on `127.0.0.1:2333` by default and stores notes in `.reme` under the launch directory. Set `workspace.root` at startup to choose another workspace.

## Terminal 2 · Check the connection {#verify}

```bash
reme health_check
```

Look for `"ready": true`, then [explore memory](./quick_start.md) or [connect your agent](./quick_start_agent.md). Startup can take a few seconds. If the connection keeps failing, [check the service and port](./troubleshooting.md#connection). To summarize new conversations, stop the file service and [choose a model and session sources](./quick_start_context.md#model).

::: details Check Shell and Python
Expect `Hello from ReMe` followed by `42`.

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

## Other installation options {#install}

The [PyPI package](https://pypi.org/project/reme-ai/) is called `reme-ai`. It provides the `reme` command.

- For reading, writing and searching notes with Local or SQLite, install the base package with `pip install "reme-ai>=0.5"`. The Python example above also needs the `python` extra on the server.
- To run from source, use a ReMe 0.5 checkout. If you [download the source ZIP](https://github.com/agentscope-ai/ReMe/archive/main.zip), extract it and check that the version in `reme/_version.py` matches this guide. Run `pip install -e ".[core,python]"` in the repository root. For engine changes, see the [Rust guide](../../rust/README.md).

## Other storage backends {#storage}

Stop the file service with Ctrl+C and choose one of the commands below. SSH and SFTP require the `core` extras.

::: code-group

```bash [SQLite]
reme start config=file_system workspace.root=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.file-system.default.refs.storage=notes
```

```bash [SSH]
reme start config=file_system workspace.root=.reme-shell-demo/ssh \
  components.storage.remote.backend=ssh \
  components.storage.remote.settings.host=user@example.com \
  components.storage.remote.settings.path=/srv/notes \
  components.file_system.file-system.default.refs.storage=remote
```

```bash [SFTP]
reme start config=file_system workspace.root=.reme-shell-demo/sftp \
  components.storage.remote.backend=sftp \
  components.storage.remote.settings.host=user@example.com \
  components.storage.remote.settings.path=/srv/notes \
  components.file_system.file-system.default.refs.storage=remote
```

:::

SQLite saves notes in a database inside the workspace. SSH requires a remote shell and standard Unix tools. SFTP requires only the SFTP subsystem. Replace `user@example.com` and `/srv/notes` with your login and an existing, empty, writable directory. Each storage backend uses its configured location. See [Workspaces and storage](./file_system.md).

## Service management and troubleshooting

Press Ctrl+C in terminal 1 to stop the service. To restart, return to the original directory and repeat the same [start command](#start). From another directory, pass the original workspace’s absolute path as `workspace.root`.

::: details Check the installed package and connected service

`reme version` reports the version of the **connected service**. Use the following commands to check your local environment and the service separately.

| What to check | Command |
| --- | --- |
| Package in the current Python environment | `pip show reme-ai` |
| Daemon and service address for this workspace | `reme daemon status` |
| Version of the connected service | `reme version` |
| Commands available to this client | `reme help` |

:::

::: details The service is already running or the port is busy

`ERROR already_running` means the same instance is already active in this workspace. Run `reme daemon status` in the launch directory and check `url` and `ready`. If you set `workspace.root` at startup, pass it here too.

If `state` is `failed`, [check the service log](./troubleshooting.md#connection). If the port is busy, press Ctrl+C to stop this attempt and retry on a free port. To run a second service alongside the first, give it a separate port and workspace. For example, run this in terminal 1.

```bash
reme start config=file_system service.port=2444 workspace.root=.reme-shell-demo/second
```

In terminal 2, use `workspace.root` from the same directory to check the local daemon. Use `--url` to connect to the service on the chosen port. Include that address in later client commands too.

```bash
reme daemon status workspace.root=.reme-shell-demo/second
reme health_check --url http://127.0.0.1:2444
reme version --url http://127.0.0.1:2444
```

:::

::: details Why is search empty when the service is healthy?

A `"ready": true` response means the components have started. Indexes may still be rebuilding. Inspect the detailed status with this command.

```bash
reme health_check --json
```

`answer.ready` indicates worker readiness. Use Shell to read files directly while the indexes rebuild. See [troubleshooting](./troubleshooting.md).
:::
