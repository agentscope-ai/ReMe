# 安装与启动

## 终端一 · 安装并启动文件服务 {#start}

使用 Python 3.11+，在空目录里运行下面两条命令。文件服务无需模型或 API 密钥。服务已在运行时，直接[验证连接](#verify)。

```bash
pip install "reme-ai[core,python]>=0.5"
reme start config=file_system
```

看到 `127.0.0.1:2333` 后，保持终端一运行。默认使用本地存储，笔记保存在当前目录的 `.reme` 中。可在启动时用 `workspace.root` 指定其他工作区。

## 终端二 · 验证连接 {#verify}

```bash
reme health_check
```

看到 `ready=true` 即可[体验记忆](./quick_start.md)或[接入你的 Agent](./quick_start_agent.md)。如需自动整理新会话，先停止文件服务，[配置模型并选择允许读取的日志](./quick_start_context.md#model)，再用 `reme start` 启动完整服务。

::: details 验证 Shell 和 Python
下面两条命令应依次输出 `Hello from ReMe` 和 `42`。

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

## 其他安装方式 {#install}

[PyPI](https://pypi.org/project/reme-ai/) 上的包名是 `reme-ai`，安装后使用 `reme` 命令。

- 只用 Local 或 SQLite 存储文件时，可以安装基础包 `pip install "reme-ai>=0.5"`。
- 从源码运行时，[下载并解压源码](https://github.com/agentscope-ai/ReMe/archive/main.zip)，在仓库根目录运行 `pip install -e ".[core,python]"`。修改引擎时见 [Rust 开发指南](../../rust/README_ZH.md)。

## 其他存储后端 {#storage}

按 Ctrl+C 停止文件服务，再任选一条命令启动。SSH 和 SFTP 需要 `core` 依赖。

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

SQLite 将笔记保存在工作区的数据库中。SSH 需要远端提供 Shell 和常用 Unix 工具，SFTP 只需要 SFTP 子系统。请把 `user@example.com` 和 `/srv/notes` 换成自己的登录地址和已有的可写空目录。每个存储后端只访问配置指定的位置。详见[工作区与存储](./file_system.md)。

## 服务管理与排查

在终端一按 Ctrl+C 停止服务。重启时回到原目录，执行同一条[启动命令](#start)。换了目录时，用 `workspace.root` 指定原工作区的绝对路径。

::: details 查看安装包和已连接的服务

`reme version` 显示当前连接的**服务端版本**。用下面的命令分别检查本地环境和服务。

| 想确认什么 | 运行命令 |
| --- | --- |
| 当前 Python 环境安装了哪个包 | `pip show reme-ai` |
| 本机发现了哪个 ReMe 服务 | `reme daemon status` |
| 当前连接的服务运行哪个版本 | `reme version` |
| 这个服务允许调用哪些命令 | `reme help` |

:::

::: details 提示服务已在运行或端口被占用

看到 `reme already running`，说明目标地址已有 ReMe 服务。新命令不会替换原服务的配置或工作区。先用 `reme daemon status` 查看本机发现的地址、端口和进程 ID。

如果要保留原服务，或看到 `port 2333 occupied`，给新服务选择空闲端口和独立工作区。在终端一运行以下命令。

```bash
reme start config=file_system service.port=2444 workspace.root=.reme-shell-demo/second
```

终端二及后续教程中的客户端命令都要指定同一个端口。注意启动服务用 `service.port`，调用服务用 `--url`。

```bash
reme health_check --url http://127.0.0.1:2444
reme version --url http://127.0.0.1:2444
```

:::

::: details 服务已启动，为什么还搜不到文件？

`ready=true` 表示组件已启动，索引可能仍在重建。运行下面的命令查看详细状态。

```bash
reme health_check --json
```

`answer.ready` 表示工作进程已可服务。索引重建期间可用 Shell 直接读文件，参见[故障排查](./troubleshooting.md)。
:::
