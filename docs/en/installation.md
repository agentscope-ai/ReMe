# Install and run ReMe

Pick a guide first. The table shows the basic commands. Install ReMe before starting the service for your guide.

| Goal | Start command | Model for ReMe | Skill |
| --- | --- | --- | --- |
| [Explore memory](./quick_start.md) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | No | No |
| [Connect your agent](./quick_start_agent.md) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | No | Yes, for this guide |
| [Explore context](./quick_start_context.md) | `reme start` | Yes | No |

For memory or agent access, follow all four steps to start one shared file service. For automatic session summaries, finish step 2 and go straight to [model setup](./quick_start_context.md#model).

The first two commands use the same demo folder, separate from your default workspace. Step 3 also covers other storage options. **If the service is already running, [check the connection](#verify) first.** To switch from file access to automatic processing, press Ctrl+C in the original terminal and wait for shutdown before restarting.

## 1. Prepare a Python environment

ReMe requires Python 3.11 or later. These examples use Bash or Zsh. Open two terminals in the same directory. Terminal 1 runs the service and terminal 2 sends commands.

If you already have a suitable virtual environment, activate it in both terminals and [skip to installation](#install). To create a new environment, run these commands in terminal 1.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install ReMe {#install}

In terminal 1, install the `reme-ai` Python package. It provides the `reme` command. We recommend the `core` extras so you can use the same environment for automatic context updates later.

```bash
python -m pip install "reme-ai[core]"
```

::: details Already have a source checkout?
Run this command at the root of the [ReMe repository](https://github.com/agentscope-ai/ReMe) instead of the installation command above. An editable install uses your checkout directly.

```bash
python -m pip install -e ".[core]"
```

If you also changed the Rust engine, install Rust 1.100.1 and a system linker, then replace the last command with `python -m pip install ./rust -e ".[core]"` to build the engine and install `reme-ai` together.
:::

Check that the package is installed in the current Python environment.

```bash
python -m pip show reme-ai
```

Look for the installation directory under `Location`. If pip finds the package but your shell cannot find `reme`, check that you activated the corresponding environment in this terminal.

## 3. Terminal 1 · Choose storage and start the service {#start}

Start with **Local** to open Markdown files directly in the workspace. Run one of the commands below and **leave terminal 1 open**.

::: code-group

```bash [Local]
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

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

**SQLite** stores notes in a database inside the workspace. For remote files, choose **SSH** for a host with a shell and standard Unix tools, or **SFTP** for a host with only the SFTP subsystem. Replace `user@example.com` and `/srv/notes` with your login and an existing, empty, writable directory. See [File system](./file_system.md).

The default HTTP address is `127.0.0.1:2333`. Switch to terminal 2 once the service is listening.

| Option | Tutorial setting | If omitted |
| --- | --- | --- |
| `config` | `file_system` supports file operations, search and queries for existing summaries | `default` also starts session collection and model processing |
| `workspace_dir` | Each example uses a separate local workspace | Uses `.reme` under the directory where you start the service |

**The service selects the workspace.** With local storage, the client path `remefs://project/mailer/mon.md` refers to `project/mailer/mon.md` inside that workspace. Later commands can access the same note by connecting to the same service. You only pass `workspace_dir` at startup.

## 4. Terminal 2 · Verify the service {#verify}

If you created `.venv` in step 1, activate it in terminal 2. For another environment, substitute its activation command.

```bash
source .venv/bin/activate
reme health_check
```

A response of `healthy` means the components have started. Run two commands to check ReMe Shell and the Python sandbox without changing any notes.

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```

You should see these two lines in order.

```text
Hello from ReMe
42
```

Both the service and the client are ready. Leave the service running and continue in terminal 2 with [Explore memory](./quick_start.md) or [Connect your agent](./quick_start_agent.md).

## Service management and troubleshooting

Press Ctrl+C in terminal 1 to stop the service. Notes stay in the selected store. Changing backends does not migrate them. To restart, return to the original directory and repeat the [start command](#start). If you start from another directory, pass the absolute path of the original workspace as `workspace_dir`.

::: details How do I upgrade ReMe?

If you installed the release with pip, stop the service, run the upgrade and start the service again.

```bash
python -m pip install --upgrade "reme-ai[core]"
```

:::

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
