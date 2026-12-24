# Services and permissions

Suppose a teammate needs to inspect project notes without editing files or running Python. Check three things. **Who can connect? Which commands are available? Which files can those commands use?**

![A Shell request from client to file system](../figure/reme5/request.svg)

## Who can connect? {#token}

For local use, keep the default `127.0.0.1:2333`. To change ports, use `service.port=2444` on the service and `port=2444` on the client. Inside a container, `127.0.0.1` refers to that container.

For token authentication, set `REME_API_TOKEN` in the service environment before startup. Clients need the same value. The token controls access to the service. Sharing it does not create separate per-user file permissions.

| Client | Where to supply the token |
| --- | --- |
| CLI or local MCP bridge | `REME_API_TOKEN` in the client process environment |
| HTTP or network MCP | `X-ReMe-API-Token` header, as in the [curl example](./http_api.md) |

The [service](../../reme/services/base.py) reads the token at startup. A [startup check](../../reme/services/access.py) requires authentication for a non-loopback listener with a Python job enabled. Use a trusted network and encrypted connection between machines. Keep tokens out of URLs and source control.

## Publish only the jobs you need

Save this configuration as `reader.yaml` and start an isolated example in a new terminal. The job list controls which commands are visible. The separate `read_only` setting prevents file changes.

```yaml
extends: file_system
service:
  port: 2444
  jobs: [health_check, help, shell]
components:
  file_system:
    default:
      read_only: true
```

Create the two local directories first. [Read-only mode](../../reme/components/file_system/service.py) skips directory creation. Stop any previous demo using port 2444.

```bash
mkdir -p .reme-demo-reader/project .reme-demo-reader/session
reme start config=reader.yaml workspace_dir=.reme-demo-reader
```

In another terminal, check that help lists just the three selected jobs. The second command prints `ok`. The write should be rejected.

```bash
reme help port=2444
reme shell port=2444 cmd="echo ok"
reme shell port=2444 cmd="echo test > remefs://project/check.md"
```

## Limit Shell to project files

The `read_only` setting controls writes. To narrow reads as well, append this block to the same `reader.yaml`. Align `jobs` with `service` at the top level.

```yaml
jobs:
  shell:
    steps:
      - backend: fs_shell_step
        read_paths: [project_dir]
        write_paths: []
```

Restart and list the project directory and the session directory. The first read is allowed and may print nothing for an empty directory. The second should be denied.

```bash
reme shell port=2444 cmd="ls remefs://project"
reme shell port=2444 cmd="ls remefs://session"
```

The [file step](../../reme/steps/file_system/_base.py) resolves `project_dir` to the whole project root, including other projects. This example changes only Shell. Review the scopes of `search` and `python` separately if you expose them later.

## Why can help list a command the assistant cannot use?

Check [job scope](../../reme/core/job_scope.py) in this order. Mentioning a command in help or a skill cannot grant access.

| Check | Effect |
| --- | --- |
| Preset and `enabled` | The `file_system` preset provides `list_context`; `default` adds `manage_agent`. Disabled jobs cannot run or be published. |
| `exposure` | `internal` keeps a job private, `http` allows HTTP access, and `tool` also supports tools. Background jobs stay internal. Cron jobs default to internal. MCP skips streaming jobs. |
| [`commands`](./configuration.md#commands) | Shell and Python share a file system allowlist. Each Step and the current task can only narrow it. |
| `service.jobs` | Select enabled, publishable jobs by their raw names. An empty list publishes none. Nested calls can only narrow the scope. |
| Transport | Network MCP cannot select local paths on the client. For uploads and downloads, see [local transfers](./integration.md#file-transfers). |
| Batch and paths | A [Context Agent](./context_agent.md) has a private `read_inbox` for the current batch. Shell and Python can write within the authorized target directory only after reading all required batch inputs. Editing a description never grants access. |

## Who owns resources in an embedded application?

The service owns the application lifecycle. Embedded callers use `async with Application(**config)`. To host a service, select it with `create_service(app)`. Components declare dependencies with `bind()`, and steps resolve components with `Ref`. Dependencies start first and close in reverse order.

Only supervised workers load private management jobs. A restart reserves the request and waits for HTTP acknowledgement before handing off. See [deployment](./deployment.md) for running the service, the [backup checklist](./backup.md#scope) before moving hosts and the [Job API](./reference/jobs.md) for parameters.
