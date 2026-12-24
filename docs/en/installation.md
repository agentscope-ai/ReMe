# Install and run ReMe

Start with the **file service**. Keep it running in one terminal and send commands from another. If it is already running, [check the connection](#verify).

- **File service** (`reme start config=file_system`). Read, write and search notes, run Shell and Python, and look up existing summaries without a model. [Explore memory](./quick_start.md) and [Connect your agent](./quick_start_agent.md) can share this service.
- **Full service** (`reme start`). This also collects conversations, updates summaries and supports reminders. To [explore context](./quick_start_context.md), finish step 2, then [configure a model and choose which logs to share](./quick_start_context.md#model) before you start the service.

## 1. Prepare a Python environment

This tutorial uses **ReMe 5 (`reme-ai` 0.5.0)**. The 0.4.x releases lack the `file_system` preset and the `reme-cli` skill used here. [Download the matching source ZIP](https://github.com/agentscope-ai/ReMe/archive/b1ce7acc9af47572e41a9cbf0e64518ea242b6e4.zip) and extract it, or use an existing ReMe 5 checkout.

Open two terminals in the repository root, the directory containing `pyproject.toml`. The examples use Bash or Zsh and require Python 3.11 or later. Create an environment in terminal 1. If you already have one, activate it in both terminals and [skip to step 2](#install).

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Terminal 1 · Install ReMe {#install}

The base package supports the file service with Local or SQLite storage. For automatic summaries, SSH or SFTP, use the `core` installation below instead.

```bash
python -m pip install -e .
python -m pip show reme-ai
```

The `reme-ai` package provides the `reme` command. Check the `Version` field. This checkout should report `0.5.0`.

::: details Install the core extras for the full service or remote storage
Run these commands in the same environment and source directory. This also works if you already installed the base package.

```bash
python -m pip install -e ".[core]"
python -m pip show reme-ai
```
:::

::: details Install or upgrade from PyPI
Once [PyPI](https://pypi.org/project/reme-ai/) offers 0.5.0 or later, you can use this command in your environment in place of the source install. If no matching release is available, use the source instructions above. Stop the old service before upgrading and restart it afterward.

```bash
python -m pip install --upgrade "reme-ai[core]>=0.5.0"
```
:::

::: details Working on the Rust engine?
The normal installation includes the pinned `reme-engine` package. To compile your own changes, install Rust 1.100.1 and a system linker, then run `python -m pip install ./rust -e ".[core]"` from the repository root.
:::

## 3. Terminal 1 · Start the file service {#start}

The default **Local** backend saves Markdown files that you can open directly. This command gives the tutorial its own workspace so you can return to the same notes later.

```bash [Local]
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

When the service starts listening on `127.0.0.1:2333`, **leave terminal 1 open** and switch to terminal 2. You only pass `workspace_dir` at startup. It defaults to `.reme` inside the launch directory.

:::: details Use SQLite, SSH or SFTP
Choose one of these commands in place of the Local command above. Stop a running service with Ctrl+C before switching. For SSH and SFTP, install the `core` extras in [step 2](#install) first.

::: code-group

```bash [SQLite]
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

```bash [SSH]
reme start config=file_system workspace_dir=.reme-shell-demo/ssh \
  components.storage.remote.backend=ssh \
  components.storage.remote.host=user@example.com \
  components.storage.remote.path=/srv/notes \
  components.file_system.default.storage=remote
```

```bash [SFTP]
reme start config=file_system workspace_dir=.reme-shell-demo/sftp \
  components.storage.remote.backend=sftp \
  components.storage.remote.host=user@example.com \
  components.storage.remote.path=/srv/notes \
  components.file_system.default.storage=remote
```

:::

SQLite saves notes in a database inside the workspace. SSH requires a remote shell and standard Unix tools. SFTP requires only the SFTP subsystem. Replace `user@example.com` and `/srv/notes` with your login and an existing, empty, writable directory. Switching backends leaves your notes in the original store. See [Workspaces and storage](./file_system.md).
::::

## 4. Terminal 2 · Verify the service {#verify}

Activate the environment in the same directory. If you use another environment, replace the first line.

```bash
source .venv/bin/activate
reme version
reme health_check
```

With the source above you should see `0.5.0` and `healthy`. The first command after activation checks the connected server’s version. The second confirms that the components have started.

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```

If you see `Hello from ReMe` followed by `42`, Shell and Python both work. Keep the service running and continue with [Explore memory](./quick_start.md) or [Connect your agent](./quick_start_agent.md).

## Service management and troubleshooting

Press Ctrl+C in terminal 1 to stop the service. To restart, return to the original directory and repeat the same [start command](#start). From another directory, pass the original workspace’s absolute path as `workspace_dir`.

::: details Why does the version look unchanged?

`reme version` reports the version of the **connected service**. If the old process is still running, you may see its version even after updating the package in your terminal.

| What to check | Command |
| --- | --- |
| Package in the current Python environment | `python -m pip show reme-ai` |
| ReMe service discovered on this machine | `reme find_reme` |
| Version of the connected service | `reme version` |
| Commands available to this client | `reme help` |

:::

::: details The service is already running or the port is busy

If you see `reme already running`, a ReMe service already owns that address. The new command leaves its configuration and workspace unchanged. Run `reme find_reme` to check the host, port and process ID discovered locally.

To keep the existing service running, or if you see `port 2333 occupied`, choose a free port and a separate workspace. Run this in terminal 1.

```bash
reme start config=file_system service.port=2444 workspace_dir=.reme-shell-demo/second
```

In terminal 2, specify the same port on each client command, including those in later tutorials. Use `service.port` to start the service and `port` to call it.

```bash
reme health_check port=2444
reme version port=2444
```

:::

::: details Why is search empty when the service is healthy?

A `healthy` response means the components have started. Indexes may still be rebuilding. Inspect the detailed status with this command.

```bash
reme health_check cli_json=true
```

Under `metadata.health.components`, `is_started` reports whether a component has started and `index_ready` indicates whether its index is ready. While the full-text index is rebuilding, use Shell to read files directly. See [Troubleshooting](./troubleshooting.md) for further checks.
:::
