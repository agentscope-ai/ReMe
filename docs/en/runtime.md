# Services and permissions

Before sharing notes, decide who can connect, which commands they can use and which directories each command can read or write. The read-only example below shows how these settings work together.

![A Shell request from client to file system](../figure/reme5/request.svg)

## Who can connect? {#token}

For local use, keep the default `127.0.0.1:2333`. To change ports, use `service.port=2444` on the service and `port=2444` on the client. Inside a container, `127.0.0.1` refers to that container.

For token authentication, set `REME_API_TOKEN` in the service environment before startup. Clients need the same value. The token controls access to the service. Sharing it does not create separate per-user file permissions.

| Client | Where to supply the token |
| --- | --- |
| CLI or local MCP bridge | `REME_API_TOKEN` in the client process environment |
| HTTP or network MCP | `X-ReMe-API-Token` header, as in the [curl example](./http_api.md) |

The [service](../../reme/services/base.py) reads the token at startup. A [startup check](../../reme/services/access.py) requires authentication for a non-loopback listener with a Python job enabled. Use a trusted network and encrypted connection between machines. Keep tokens out of URLs and source control.

<a id="publish-only-the-jobs-you-need"></a>

## Allow project reads and disable Python {#reader}

Save the following as `reader.yaml`. This service exposes only the health check, help and Shell. Shell can read project files. It cannot write files or run Python.

```yaml
extends: file_system
service:
  port: 2444
  jobs: [health_check, help, shell]
components:
  file_system:
    default:
      read_only: true
jobs:
  refresh_indexes:
    enabled: false
  reconcile_indexes:
    enabled: false
  python:
    enabled: false
  shell:
    steps:
      - backend: fs_shell_step
        read_paths: [project_dir]
        write_paths: []
```

The two job settings have different effects. `service.jobs` limits direct client calls. **Hiding the Python job alone still allows Python in Shell.** In this preset, `jobs.python.enabled: false` disables the standalone job and both [`python` and `python3` inside Shell](../../reme/steps/file_system/execution.py).

The Shell commands in this example read files directly. The two index jobs inherited from `file_system` run in the background even when omitted from `service.jobs`. Disable both to prevent them from trying to save snapshots in the read-only workspace.

The [file step](../../reme/steps/file_system/_base.py) resolves `project_dir` to the entire project root, including **every project** in it. To share a single project, use an isolated workspace containing only the approved files. If you later expose other jobs such as `search`, review their read permissions separately.

Create the two empty directories in terminal one. [Read-only mode](../../reme/components/file_system/service.py) skips directory creation. Check that port 2444 is free before starting the service.

```bash
mkdir -p .reme-demo-reader/project .reme-demo-reader/session
reme start config=reader.yaml workspace_dir=.reme-demo-reader
```

<a id="limit-shell-to-project-files"></a>

## Verify the permissions {#verify}

In terminal two, check that help lists only `health_check`, `help` and `shell`. The second command can list projects. An empty directory may produce no output.

```bash
reme help port=2444
reme shell port=2444 cmd="ls remefs://project"
```

Run the commands separately. **All three should fail.** Check session reads, project writes and Python execution. Use an unused `check.md` path and verify the write fails for lack of permission and creates no file. Even on the wrong service, `set -C` protects existing files.

```bash
reme shell port=2444 cmd="ls remefs://session"
reme shell port=2444 cmd="set -C && echo test > remefs://project/check.md"
reme shell port=2444 cmd="python -c 'print(42)'"
```

Check the exit status and error message. If you see `42` or a successful write, verify the port, the YAML loaded at startup and the indentation of `jobs`. Restart after changes and repeat the checks.

## Why can help list a command the assistant cannot use?

Check [job scope](../../reme/core/job_scope.py) in this order. Mentioning a command in help or a skill cannot grant access.

| Check | Effect |
| --- | --- |
| Preset and `enabled` | The `file_system` preset provides `list_context`; `default` adds `manage_agent`. `enabled` defaults to `true`. Set it to `false` to stop execution and publication. |
| `expose` | `false` keeps a Job internal. `true` allows HTTP, MCP and CLI calls. Ordinary and streaming Jobs default to `true`. Cron Jobs default to `false`. Background Jobs stay internal. MCP and agents skip streams. |
| [`commands`](./configuration.md#commands) | Shell and Python share a file system allowlist. Each Step and the current task can only narrow it. |
| `service.jobs` | Select enabled, publishable jobs by their raw names. An empty list publishes none. Nested calls can only narrow the scope. |
| `service.injected_job_kwargs` | MCP applies fixed values to the tool's input rules. For example, fixing `list_context` to `type: project` lets the caller pass just `project_name`. HTTP and MCP reject overrides. |
| Transport | Network MCP cannot select local paths on the client. For uploads and downloads, see [local transfers](./integration.md#file-transfers). |
| Batch and paths | A [Context Agent](./context_agent.md) has a private `read_inbox` for the current batch. Shell and Python can write within the authorized target directory only after reading all required batch inputs. Editing a description never grants access. |

Local CLI calls also check `expose`. With `jobs.version.expose=false`, `reme start job=version` fails, but the application can still call `app.run_job("version")`. `service.jobs` limits the Jobs published by the service.

## Who owns resources in an embedded application?

The service owns the application lifecycle. Embedded callers use `async with Application(**config)`. To host a service, select it with `create_service(app)`. Components declare dependencies with `bind()`, and steps resolve components with `Ref`. Dependencies start first and close in reverse order.

After `replace_component()`, consumers use the new dependency even if you replaced it while stopped. If startup fails, rollback waits for the file engine workers to exit. ReMe closes model clients it creates. Callers close any models or HTTP clients they supply.

When a valid cron schedule runs out of dates, the job waits for `wake_on` or shutdown. An event runs the scheduled steps without repeating `init_steps`.

Only supervised workers load [`restart_service`](./http_api.md#restart). It is exposed by default. If you set `service.jobs`, include `restart_service` to allow remote restarts. Set `jobs.restart_service.expose=false` to close all external entry points for this Job. See [deployment](./deployment.md) for running the service and the [Job API](./reference/jobs.md) for parameters.

If the replacement fails to start, the supervisor retries the last healthy configuration once. It keeps the resolved settings in memory, so editing the YAML cannot redirect recovery to another workspace. Check the new run ID before making further requests.
