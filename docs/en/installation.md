# Install and run ReMe

Use Python 3.11+ on Linux or macOS. Open two terminals in the same Python environment. If ReMe is already running, [verify the service](#verify). On Windows, [connect to a running service or run a single job locally](./runtime.md).

## 1. Install ReMe {#install}

In **terminal 1**, choose one method. Both install the `reme` command and the `core` extras for File System and Context Agent. You can switch modes without reinstalling.

### From PyPI {#pypi}

Install the [`reme-ai` package](https://pypi.org/project/reme-ai/) to get started.

```bash
pip install "reme-ai[core]"
```

### From source {#source}

Use an editable install to work on ReMe. Changes to Python source files take effect when you restart the service.

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install -e ".[core]"
```

If you already have a checkout or [downloaded the source ZIP](https://github.com/agentscope-ai/ReMe/archive/main.zip), run just the last command in the directory containing `pyproject.toml`. For engine changes, see the [Rust guide](../../rust/README.md).

## 2. Start ReMe {#start}

In **terminal 1**, open the directory where you want to keep your workspace. Choose **one** mode below and leave the service running. To switch modes, stop it with Ctrl+C first.

### File System {#file-system}

Start here to read, write and search notes with Shell and Python. The file service needs no model or API key.

```bash
reme start config=file_system
```

### Context Agent (default) {#context-agent}

With no `config` argument, ReMe loads `default.yaml`. It runs the file service and automatically summarizes new conversations.

The command below uses the Codex backend. First, [configure a model that supports tool calling](./quick_start_context.md#model) in the `.env` file in your launch directory.

By default, ReMe sends new conversations from `~/.codex/sessions` and `~/.claude/projects` to that model. To collect from just one client or use another backend, [choose the matching startup command](./quick_start_context.md#start).

```bash
reme start
```

## 3. Verify the service {#verify}

In **terminal 2**, open the same directory and run the following command. You can do this even if terminal 1 only shows the ReMe logo.

```bash
reme health_check
```

Startup can take a few seconds. Once you see `"ready": true`, [explore memory](./quick_start.md) or [connect your agent](./quick_start_agent.md). If you started Context Agent, you can also [check a session summary](./quick_start_context.md#chat).

The service listens on `127.0.0.1:2333` by default. ReMe stores notes in `.reme` under the launch directory unless you set `workspace.root` at startup. If you can't connect, [check the service and port](./troubleshooting.md#connection).

::: details Check Shell and Python
Expect `Hello from ReMe` followed by `42`.

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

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
