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

如果已有本地仓库，或已[下载源码压缩包](https://github.com/agentscope-ai/ReMe/archive/main.zip)并解压，在包含 `pyproject.toml` 的仓库根目录执行最后一条命令即可。修改引擎时见 [Rust 开发指南](../../engine/README_ZH.md)。

## 2. 启动 ReMe {#start}

在**终端一**进入准备存放工作区的目录，选择下面**一种**模式启动，保持服务运行。切换模式前，先按 Ctrl+C 停止当前服务。

### File System（文件服务） {#file-system}

想先用 Shell 和 Python 读写、搜索笔记，启动文件服务即可，无需模型或 API 密钥。

```bash
reme start 'plugins=["file-system"]'
```

### Context Agent（默认模式） {#context-agent}

不指定 `config` 和 `plugins` 时，`reme start` 加载 `default.yaml`，同时提供文件服务和会话整理。单独传 `plugins=["context"]` 只注册上下文层的实现，采集器和助手需要由[预设](./configuration.md)或自定义配置创建。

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

SQLite 将笔记保存在工作区的数据库中。SSH 需要远端提供 Shell 和常用 Unix 工具，SFTP 只需要 SFTP 子系统。请把 `user@example.com` 和 `/srv/notes` 换成自己的登录地址和已有的可写空目录。每个存储后端只访问配置指定的位置。详见[工作区与存储](./file_system.md)。

## 停止与重启 {#restart}

在终端一按 Ctrl+C 停止服务。要继续使用原有笔记，在原目录用同一组启动参数重启。换目录时，传入原工作区的绝对路径 `workspace.root`，并检查相对路径和 `.env`。

- 用 `pip show reme-ai` 查本机安装包，`reme version` 查连接的服务，`reme help` 查它公开的命令。
- 端口被占用或看到 `already_running` 时，先看[服务和端口检查](./troubleshooting.md#connection)。
- 服务就绪后，索引还可能在刷新。先用 Shell 读文件，再[检查搜索结果](./troubleshooting.md#search-check)。
