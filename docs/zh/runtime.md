# 服务与权限

![A Shell request from client to file system](../figure/reme5/request.svg)

守护进程请在 Linux 或 macOS 上启动。Windows 可以使用 Python SDK、用 `reme run` 在本机执行 Job，或通过 CLI 连接已启动的服务。

## 谁能连接？ {#token}

默认监听 `127.0.0.1:2333`。改端口时，启动服务用 `service.port=2444`，客户端用 `--url http://127.0.0.1:2444` 或设置 `REME_URL`。

在服务和 CLI 的环境中设置 `REME_TOKEN` 即可启用口令验证。[HTTP](./http_api.md#token) 和 [MCP](./mcp.md) 客户端发送 `Authorization: Bearer …`。持有口令即可调用所有已公开的 Job。监听非回环地址必须设置口令。未设置口令时，能连到本机服务的人都可调用这些 Job。私有服务应留在可信网络中。文件访问仍受工作区、存储和 Step 配置约束。

## 只读项目文件 {#reader}

保存为 `reader.yaml`。这里关闭整个文件系统的写权限和 Python，将 Shell 限制在项目目录内。其他启用的 Job 保持默认可见性。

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

先创建项目目录。即使 Step 请求写权限，[FileSystem](../../reme/plugins/file_system/components/file_system/service.py) 也会遵守 `read_only`。命令列表同时排除了 Shell 中的 `python` 和 `python3`。

将 `jobs.file-system.shell.allowed_paths` 设为 `["remefs://project/team"]`，可把整个 Job 限制在同一个子目录内。各 Step 需要不同范围时，分别设置 `steps[].settings.allowed_paths`。同一个 Job 只能选一种写法，同时设置会在启动时报错。

Local、SQLite 和 SFTP 都使用 ReMeFS URI。实际权限取全局 `allowed_paths`、Job 或 Step 的 `allowed_paths`、Agent 注入的 `_allowed_paths` 以及 Step 读写权限的交集。未设置时不额外限制，空列表禁止访问。已有文件在本次调用内只授权该文件本身，目录或尚不存在的路径覆盖其子树。

```bash
mkdir -p .reme-demo-reader/project
reme start config=reader.yaml workspace.root=.reme-demo-reader
```

## 验证权限 {#verify}

在另一个终端检查 Job 列表并读取目录。最后两条命令应当失败。

```bash
export REME_URL=http://127.0.0.1:2444
reme help
reme shell cmd="ls remefs://project"
reme shell cmd="ls remefs://session"
reme shell cmd="echo test > remefs://project/check.md"
```

`enabled: false` 停止 Job 执行，包括定时触发。`expose: false` 让启用的 Job 对 CLI、HTTP 和 MCP 隐藏，内部仍可调用或定时触发。例如 `read_inbox` 只能在处理批次内使用。Step 可以进一步收窄文件权限。

## 在程序中使用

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

[应用](../../reme/app/core/application.py)按依赖逆序关闭组件。这个嵌入示例不会运行定时任务。[由守护进程托管的服务](./configuration.md#framework-jobs)运行定时任务，并支持[替换工作进程](./http_api.md#restart)。
