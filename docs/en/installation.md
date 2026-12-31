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

If you already have a checkout or [downloaded the source ZIP](https://github.com/agentscope-ai/ReMe/archive/main.zip), run just the last command in the directory containing `pyproject.toml`. For engine changes, see the [Rust guide](../../engine/README.md).

## 2. Start ReMe {#start}

In **terminal 1**, open the directory where you want to keep your workspace. Choose **one** mode below and leave the service running. To switch modes, stop it with Ctrl+C first.

### File System {#file-system}

Start here to read, write and search notes with Shell and Python. The file service needs no model or API key.

```bash
reme start 'plugins=["file-system"]'
```

### Context Agent (default) {#context-agent}

With neither `config` nor `plugins`, `reme start` loads `default.yaml` for file access and conversation summaries. Passing only `plugins=["context"]` registers the Context implementations. A [preset](./configuration.md) or custom configuration supplies the collectors and agents.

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
reme start 'plugins=["file-system"]' workspace.root=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.refs.storage=notes
```

```bash [SSH]
reme start 'plugins=["file-system"]' workspace.root=.reme-shell-demo/ssh \
  components.storage.remote.backend=ssh \
  components.storage.remote.settings.host=user@example.com \
  components.storage.remote.settings.path=/srv/notes \
  components.file_system.default.refs.storage=remote
```

```bash [SFTP]
reme start 'plugins=["file-system"]' workspace.root=.reme-shell-demo/sftp \
  components.storage.remote.backend=sftp \
  components.storage.remote.settings.host=user@example.com \
  components.storage.remote.settings.path=/srv/notes \
  components.file_system.default.refs.storage=remote
```

:::

SQLite saves notes in a database inside the workspace. SSH requires a remote shell and standard Unix tools. SFTP requires only the SFTP subsystem. Replace `user@example.com` and `/srv/notes` with your login and an existing, empty, writable directory. Each storage backend uses its configured location. See [Workspaces and storage](./file_system.md).

## Stop and restart {#restart}

Press Ctrl+C in terminal 1. Start again in the same directory with the same options to reuse your notes. If you change directories, pass the original absolute `workspace.root` and check relative paths and `.env`.

- Use `pip show reme-ai` for the local package, `reme version` for the connected service and `reme help` for its public commands.
- For a busy port or `already_running`, [check the service and port](./troubleshooting.md#connection).
- Index refreshes may continue after startup. Read the file with Shell, then [check search results](./troubleshooting.md#search-check).
