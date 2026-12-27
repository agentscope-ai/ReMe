# Install and run ReMe

## Terminal 1 · Install and start the file service {#start}

Use Python 3.11+ and run these commands in an empty directory. The file service requires no model or API key. If it’s already running, [check the connection](#verify).

```bash
pip install "reme-ai[core,python]>=0.5"
reme start config=file_system
```

When you see `127.0.0.1:2333`, leave terminal 1 running. Local storage saves notes in `.reme` under the current directory. Set `workspace.root` at startup to choose another workspace.

## Terminal 2 · Check the connection {#verify}

```bash
reme health_check
```

Once you see `ready=true`, [explore memory](./quick_start.md) or [connect your agent](./quick_start_agent.md). To summarize new conversations automatically, stop the file service, [configure a model and choose which logs to share](./quick_start_context.md#model), then run `reme start` for the full service.

::: details Check Shell and Python
Expect `Hello from ReMe` followed by `42`.

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

## Other installation options {#install}

The [PyPI package](https://pypi.org/project/reme-ai/) is called `reme-ai`. It provides the `reme` command.

- For file storage with Local or SQLite only, install the base package with `pip install "reme-ai>=0.5"`.
- To run from source, [download and extract the source ZIP](https://github.com/agentscope-ai/ReMe/archive/main.zip) and run `pip install -e ".[core,python]"` in the repository root. For engine changes, see the [Rust guide](../../rust/README.md).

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
| ReMe service discovered on this machine | `reme daemon status` |
| Version of the connected service | `reme version` |
| Commands available to this client | `reme help` |

:::

::: details The service is already running or the port is busy

If you see `reme already running`, a ReMe service already owns that address. The new command leaves its configuration and workspace unchanged. Run `reme daemon status` to check the host, port and process ID discovered locally.

To keep the existing service running, or if you see `port 2333 occupied`, choose a free port and a separate workspace. Run this in terminal 1.

```bash
reme start config=file_system service.port=2444 workspace.root=.reme-shell-demo/second
```

In terminal 2, specify the same port on each client command, including those in later tutorials. Use `service.port` to start the service and `--url` to call it.

```bash
reme health_check --url http://127.0.0.1:2444
reme version --url http://127.0.0.1:2444
```

:::

::: details Why is search empty when the service is healthy?

A `ready=true` response means the components have started. Indexes may still be rebuilding. Inspect the detailed status with this command.

```bash
reme health_check --json
```

`answer.ready` indicates worker readiness. Use Shell to read files directly while the indexes rebuild. See [troubleshooting](./troubleshooting.md).
:::
