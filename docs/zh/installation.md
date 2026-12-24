# 安装与启动

准备两个终端，一个运行服务，另一个发命令。第一次用，建议先启动**文件服务**。如果服务已经在运行，直接[验证连接](#verify)。

- **文件服务**用 `reme start config=file_system` 启动。无需模型就能读写和搜索笔记、运行 Shell 和 Python、查询已有摘要。[体验记忆](./quick_start.md)和[接入你的 Agent](./quick_start_agent.md)可以共用它。
- **完整服务**用 `reme start` 启动。它还会采集对话、自动整理摘要，并支持提醒。要[体验上下文](./quick_start_context.md)，完成第 2 步后先[配置模型并选择允许采集的日志](./quick_start_context.md#model)，再启动服务。

## 1. 准备 Python 环境

本教程使用 **ReMe 5（`reme-ai` 0.5）**。0.4 系列缺少这里用到的 `file_system` 预设和 `reme-cli` Skill。可以[下载与教程匹配的源码 ZIP](https://github.com/agentscope-ai/ReMe/archive/b1ce7acc9af47572e41a9cbf0e64518ea242b6e4.zip) 并解压，或使用已有的 ReMe 5 源码。

在包含 `pyproject.toml` 的仓库根目录打开两个终端。以下命令使用 Bash 或 Zsh，需要 Python 3.11 或更新版本。在终端一创建虚拟环境。如果已有合适的环境，在两个终端分别激活它，直接进入[第 2 步](#install)。

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

## 2. 终端一 · 安装 ReMe {#install}

用 Local 或 SQLite 体验文件服务，安装基础包就够了。如果准备自动整理对话，或使用 SSH、SFTP，请直接安装下方带 `core` 的版本。

```bash
python -m pip install -e .
python -m pip show reme-ai
```

安装包名是 `reme-ai`，命令名是 `reme`。检查 `Version`，确认安装的是 `0.5` 系列。

::: details 安装完整服务或远程存储所需的 core 依赖
在同一个环境和源码目录中运行。已经装过基础包也可以直接补装。

```bash
python -m pip install -e ".[core]"
python -m pip show reme-ai
```
:::

::: details 从 PyPI 安装或升级
当 [PyPI](https://pypi.org/project/reme-ai/) 提供 0.5 或更新版本时，可以在虚拟环境中用下面的命令代替源码安装。若找不到符合条件的版本，请用上面的源码方式。升级前先停止旧服务，升级后再启动。

```bash
python -m pip install --upgrade "reme-ai[core]>=0.5"
```
:::

::: details 同时修改了 Rust 引擎？
通常会自动安装项目指定版本的 `reme-engine`。需要编译自己的修改时，准备好[项目指定的 Rust 工具链](../../rust/rust-toolchain.toml)和链接工具，在仓库根目录运行 `python -m pip install ./rust -e ".[core]"`。
:::

## 3. 终端一 · 启动文件服务 {#start}

默认使用 **Local**，笔记是可以直接打开的 Markdown 文件。这里指定独立的演示工作区，方便你随时回到这批笔记。

```bash [Local]
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

看到服务开始监听 `127.0.0.1:2333` 后，**保持终端一打开**，切到终端二。只在启动时指定 `workspace_dir`。省略时，工作区为启动目录下的 `.reme`。

:::: details 改用 SQLite、SSH 或 SFTP
下面三种启动方式任选一种，替代上面的 Local 命令。切换前请按 Ctrl+C 停止旧服务。SSH 和 SFTP 需要先在[第 2 步](#install)安装 `core` 依赖。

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

SQLite 将笔记保存在工作区的数据库中。SSH 需要远端提供 Shell 和常用 Unix 工具，SFTP 只需要 SFTP 子系统。请把 `user@example.com` 和 `/srv/notes` 换成自己的登录地址和已有的可写空目录。切换存储不会自动迁移笔记。详见[工作区与存储](./file_system.md)。
::::

## 4. 终端二 · 验证连接 {#verify}

在同一目录激活刚才的环境。如果使用其他环境，请替换第一行。

```bash
source .venv/bin/activate
reme version
reme health_check
```

第一条确认服务端版本属于 `0.5` 系列，第二条返回 `healthy` 表示组件已启动。

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```

依次看到 `Hello from ReMe` 和 `42`，说明 Shell 和 Python 都能运行。保持服务运行，继续[体验记忆](./quick_start.md)或[接入你的 Agent](./quick_start_agent.md)。

## 服务管理与排查

在终端一按 Ctrl+C 停止服务。重启时回到原目录，执行同一条[启动命令](#start)。换了目录时，用 `workspace_dir` 指定原工作区的绝对路径。

::: details 为什么安装后看到的版本没变？

`reme version` 显示当前连接的**服务端版本**。如果旧进程仍在运行，即使终端里的安装已经更新，查询结果也可能没变。

| 想确认什么 | 运行命令 |
| --- | --- |
| 当前 Python 环境安装了哪个包 | `python -m pip show reme-ai` |
| 本机发现了哪个 ReMe 服务 | `reme find_reme` |
| 当前连接的服务运行哪个版本 | `reme version` |
| 这个服务允许调用哪些命令 | `reme help` |

:::

::: details 提示服务已在运行或端口被占用

看到 `reme already running`，说明目标地址已有 ReMe 服务。新命令不会替换原服务的配置或工作区。先用 `reme find_reme` 查看本机发现的地址、端口和进程 ID。

如果要保留原服务，或看到 `port 2333 occupied`，给新服务选择空闲端口和独立工作区。在终端一运行以下命令。

```bash
reme start config=file_system service.port=2444 workspace_dir=.reme-shell-demo/second
```

终端二及后续教程中的客户端命令都要指定同一个端口。注意启动服务用 `service.port`，调用服务用 `port`。

```bash
reme health_check port=2444
reme version port=2444
```

:::

::: details 服务已启动，为什么还搜不到文件？

`healthy` 表示组件已启动，索引可能仍在重建。运行下面的命令查看详细状态。

```bash
reme health_check cli_json=true
```

在 `metadata.health.components` 中，`is_started` 表示组件是否启动，`index_ready` 表示相应索引是否就绪。全文索引尚未就绪时，可以先用 Shell 直接读取文件。更多情况见[问题排查](./troubleshooting.md)。
:::
