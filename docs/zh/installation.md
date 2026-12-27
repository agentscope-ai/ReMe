# 安装与启动

## 终端一 · 安装并启动文件服务 {#start}

在 Linux 或 macOS 上准备 Python 3.11+，两个终端使用同一 Python 环境。进入空目录，运行以下命令。文件服务无需模型或 API 密钥。已有服务时，直接[验证连接](#verify)。Windows 用户可[连接已有服务或在本机运行单个命令](./runtime.md)。

```bash
pip install "reme-ai[core,python]>=0.5"
reme start config=file_system
```

保持终端一运行。即使只看到 ReMe 标志，也可以到终端二检查连接。服务默认监听 `127.0.0.1:2333`，笔记保存在启动目录的 `.reme` 中。启动时可用 `workspace.root` 指定其他工作区。

## 终端二 · 验证连接 {#verify}

```bash
reme health_check
```

看到 `"ready": true` 后，就可以[体验记忆](./quick_start.md)或[接入你的 Agent](./quick_start_agent.md)。首次启动可能需要几秒。若一直连不上，先[检查服务状态和端口](./troubleshooting.md#connection)。要自动整理新会话，先停止文件服务，再[配置模型和会话来源](./quick_start_context.md#model)。

::: details 验证 Shell 和 Python
下面两条命令应依次输出 `Hello from ReMe` 和 `42`。

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

## 其他安装方式 {#install}

[PyPI](https://pypi.org/project/reme-ai/) 上的包名是 `reme-ai`，安装后使用 `reme` 命令。

- 只用 Local 或 SQLite 读写和搜索笔记时，可以安装基础包 `pip install "reme-ai>=0.5"`。要运行上面的 Python 示例，服务端还需安装 `python` 依赖。
- 从源码运行时，请使用 ReMe 0.5 的代码。如果选择[下载源码压缩包](https://github.com/agentscope-ai/ReMe/archive/main.zip)，解压后先检查 `reme/_version.py` 中的版本是否与本指南一致。在仓库根目录运行 `pip install -e ".[core,python]"`。修改引擎时见 [Rust 开发指南](../../rust/README_ZH.md)。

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
| 当前工作区的守护进程和服务地址 | `reme daemon status` |
| 当前连接的服务运行哪个版本 | `reme version` |
| 这个服务允许调用哪些命令 | `reme help` |

:::

::: details 提示服务已在运行或端口被占用

`ERROR already_running` 表示这个工作区的同一实例已在运行。回到启动目录运行 `reme daemon status`，查看 `url` 和 `ready`。如果启动时指定了 `workspace.root`，查询时也带上它。

如果 `state` 显示 `failed`，先[查看服务日志](./troubleshooting.md#connection)。确认端口被占用后，按 Ctrl+C 停止这次启动，再换空闲端口重试。要让两个服务同时运行，请分别指定端口和工作区。例如，在终端一运行以下命令。

```bash
reme start config=file_system service.port=2444 workspace.root=.reme-shell-demo/second
```

在终端二，从同一目录用 `workspace.root` 查询本地守护进程。用 `--url` 连接指定端口的服务，后续教程的客户端命令也要带上这个地址。

```bash
reme daemon status workspace.root=.reme-shell-demo/second
reme health_check --url http://127.0.0.1:2444
reme version --url http://127.0.0.1:2444
```

:::

::: details 服务已启动，为什么还搜不到文件？

`"ready": true` 表示组件已启动，索引可能仍在重建。运行下面的命令查看详细状态。

```bash
reme health_check --json
```

`answer.ready` 表示工作进程已可服务。索引重建期间可用 Shell 直接读文件，参见[故障排查](./troubleshooting.md)。
:::
