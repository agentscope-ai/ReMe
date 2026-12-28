# 安装与启动

在 Linux 或 macOS 上准备 Python 3.11+，打开两个使用同一 Python 环境的终端。已有服务时，直接[验证服务](#verify)。Windows 用户可以[连接已有服务或在本机运行单个命令](./runtime.md)。

## 1. 安装 ReMe {#install}

在**终端一**任选一种方式安装。两种方式都会安装 `reme` 命令和 `core` 依赖，同时支持 File System 和 Context Agent。切换模式无需重新安装。

### 从 PyPI 安装 {#pypi}

直接安装 [`reme-ai` 包](https://pypi.org/project/reme-ai/) 即可开始使用。

```bash
pip install "reme-ai[core]"
```

### 从源码安装 {#source}

如果要修改 ReMe 的代码，可以用可编辑模式安装。修改 Python 源码后，重启服务即可生效。

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install -e ".[core]"
```

如果已有本地仓库，或已[下载源码压缩包](https://github.com/agentscope-ai/ReMe/archive/main.zip)并解压，在包含 `pyproject.toml` 的仓库根目录执行最后一条命令即可。修改引擎时见 [Rust 开发指南](../../rust/README_ZH.md)。

## 2. 启动 ReMe {#start}

在**终端一**进入准备存放工作区的目录，选择下面**一种**模式启动，保持服务运行。切换模式前，先按 Ctrl+C 停止当前服务。

### File System（文件服务） {#file-system}

想先用 Shell 和 Python 读写、搜索笔记，启动文件服务即可，无需模型或 API 密钥。

```bash
reme start config=file_system
```

### Context Agent（默认模式） {#context-agent}

省略 `config` 时，ReMe 会加载 `default.yaml`。除了提供文件服务，ReMe 还会自动总结新对话。

下面的命令使用 Codex 后端。请先在启动目录的 `.env` 文件中[配置支持工具调用的模型](./quick_start_context.md#model)。

默认情况下，ReMe 会把 `~/.codex/sessions` 和 `~/.claude/projects` 中的新对话发送给该模型。如果只想采集一个客户端的对话，或要使用其他模型后端，请[选择对应的启动命令](./quick_start_context.md#start)。

```bash
reme start
```

## 3. 验证服务 {#verify}

在**终端二**进入启动 ReMe 的目录，运行以下命令。即使终端一只显示 ReMe 标志，也可以开始检查。

```bash
reme health_check
```

启动可能需要几秒。看到 `"ready": true` 后，就可以[体验记忆](./quick_start.md)或[接入你的 Agent](./quick_start_agent.md)。如果启动的是 Context Agent，还可以[查看会话摘要](./quick_start_context.md#chat)。

服务默认监听 `127.0.0.1:2333`，笔记保存在启动目录下的 `.reme` 中。启动时可用 `workspace.root` 指定其他工作区。若一直连不上，先[检查服务状态和端口](./troubleshooting.md#connection)。

::: details 验证 Shell 和 Python
下面两条命令应依次输出 `Hello from ReMe` 和 `42`。

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```
:::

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
