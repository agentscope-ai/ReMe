# Services and permissions

![A Shell request from client to file system](../figure/reme5/request.svg)

Run the daemon on Linux or macOS. On Windows, use the Python SDK, run a local Job with `reme run`, or connect the CLI to a running service.

## Authentication {#token}

Keep the listener on `127.0.0.1:2333`. For another port, set `service.port=2444` at startup. Clients use `--url http://127.0.0.1:2444` or `REME_URL`.

Set `REME_TOKEN` in the service and CLI environments to require a token. [HTTP](./http_api.md#token) and [MCP](./mcp.md) clients send `Authorization: Bearer …`. With a token configured, possession grants access to every exposed Job. Listening outside loopback requires a token. Without one, anyone who can reach the local service can call them. Keep private services on a trusted network. File access still depends on the configured workspace, storage and Step settings.

## Read-only project access {#reader}

Save `reader.yaml`. This example removes write access across the file system, disables Python, and restricts Shell to reading project files. Other enabled Jobs keep their default visibility.

```yaml
extends: file_system
service:
  port: 2444
components:
  file_system:
    file-system.default:
      settings:
        read_only: true
        commands:
          - cat
          - ls
          - rg
jobs:
  file-system.refresh_indexes:
    enabled: false
  file-system.reconcile_indexes:
    enabled: false
  file-system.python:
    enabled: false
  file-system.shell:
    steps:
      - backend: fs_shell_step
        settings:
          read_paths:
            - project_dir
          write_paths: []
```

Start with an existing project directory. [FileSystem](../../reme/plugins/file_system/components/file_system/service.py) honors `read_only` even when a Step requests a writable path. Restricting the command list also removes `python` and `python3` from Shell.

Set `jobs.file-system.shell.allowed_paths` to `["remefs://project/team"]` to limit the whole Job to one subtree. For different limits per Step, set `steps[].settings.allowed_paths` on each Step. Choose one form per Job. Configuring both prevents startup.

Local, SQLite and SFTP all use ReMeFS URIs. Each operation must satisfy the global `allowed_paths`, the Job or Step `allowed_paths`, the agent’s injected `_allowed_paths` and the Step’s read and write permissions. An omitted limit adds no restriction. An empty list denies access. An existing file grants access only to that file for the duration of the call. A directory or a path that does not yet exist covers its subtree.

```bash
mkdir -p .reme-demo-reader/project
reme start config=reader.yaml workspace.root=.reme-demo-reader
```

## Verify access {#verify}

In another terminal, check the Job list and read a directory. The last two commands should fail.

```bash
export REME_URL=http://127.0.0.1:2444
reme help
reme shell cmd="ls remefs://project"
reme shell cmd="ls remefs://session"
reme shell cmd="echo test > remefs://project/check.md"
```

`enabled: false` disables execution, including scheduled runs. `expose: false` hides an enabled Job from the CLI, HTTP and MCP while retaining internal calls and schedules. For example, `read_inbox` is available only inside a processing batch. A Step can grant less file access than the service.

## Embedded applications

```python
import asyncio

from reme import ReMe


async def main():
    async with ReMe(config="file_system", workspace={"root": ".reme-sdk"}) as app:
        result = await app.call("version")
        assert result.success, result.metadata
        print(result.answer)


asyncio.run(main())
```

The [application](../../reme/app/core/application.py) closes components in reverse dependency order. Scheduling is off in this embedded example. A [supervised service](./configuration.md#framework-jobs) runs schedules and supports [worker replacement](./http_api.md#restart).
