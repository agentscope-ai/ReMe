# 安装与启动

第一次用 ReMe，建议从“体验记忆”开始。装好后就能写笔记、搜原文。先用下表选好要试的功能，等装好 ReMe 再运行对应的命令。

| 想做什么 | 启动命令 | ReMe 需要模型 | 需要 Skill |
| --- | --- | --- | --- |
| [体验记忆](./quick_start.md) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | 否 | 否 |
| [接入你的 Agent](./quick_start_agent.md) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | 否 | 是，本教程使用 |
| [体验上下文](./quick_start_context.md) | `reme start` | 是 | 否 |

体验记忆和接入 Agent 可以共用同一个文件服务，按本页完成四步即可。想自动整理会话，完成第 2 步后直接去[配置模型](./quick_start_context.md#model)。

前两行用同一个演示目录，练习不会混进默认工作区。第 3 步还可以选别的存储方式。**服务已经在运行时，直接去[第 4 步](#verify)检查连接。** 要从文件服务切到自动整理，先在原终端按 Ctrl+C，等服务退出后再启动。

## 1. 准备 Python 环境

ReMe 需要 Python 3.11 或更新版本。以下命令使用 Bash 或 Zsh。打开两个终端，进入同一个目录。终端一负责运行服务，终端二用来发送命令。

如果已有合适的虚拟环境，在两个终端分别激活它，直接进入[安装步骤](#install)。新建环境时，在终端一运行以下命令。

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

## 2. 安装 ReMe {#install}

在终端一运行下面的命令。安装时用包名 `reme-ai`，装好后输入 `reme` 就能用。这里把 `core` 一起装上，以后想让 ReMe 自动整理对话，就能沿用这个环境。

```bash
python -m pip install "reme-ai[core]"
```

::: details 已经下载了源码？
在 [ReMe 仓库](https://github.com/agentscope-ai/ReMe)根目录用下面的命令替代上面的安装命令。可编辑安装会让当前环境直接使用这份源码。

```bash
python -m pip install -e ".[core]"
```

如果同时修改了 Rust 引擎，准备好 Rust 1.100.1 和链接工具，把最后一条命令换成 `python -m pip install ./rust -e ".[core]"`，即可在编译引擎的同时安装 `reme-ai`。
:::

可以先检查当前终端使用的 Python 环境是否已安装 ReMe。

```bash
python -m pip show reme-ai
```

输出中的 `Location` 是安装位置。如果能查到包，但运行 `reme` 时提示找不到命令，先确认当前终端已激活对应环境。

## 3. 终端一 · 选择存储并启动服务 {#start}

**第一次用，选 Local 就行。** 它把笔记保存成电脑上的 Markdown 文件，可以直接用编辑器打开。下面四种方式只选一种。启动后，**保持终端一打开**。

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

**SQLite** 把笔记存入工作区里的数据库。远程存储可选 **SSH**（需要远程 Shell 和常用 Unix 工具）或 **SFTP**（只需 SFTP 子系统）。请将 `user@example.com` 和 `/srv/notes` 换成自己的登录地址和已有的可写空目录。详见[文件系统](./file_system.md)。

默认 HTTP 地址为 `127.0.0.1:2333`。看到服务开始监听后，切换到终端二。

| 参数 | 这次选择 | 省略时的行为 |
| --- | --- | --- |
| `config` | `file_system` 提供文件操作、检索和已有摘要查询 | `default` 还会启动会话采集和模型处理 |
| `workspace_dir` | 每个示例使用独立的本地工作区 | 使用启动目录下的 `.reme` |

**笔记存在哪儿，启动服务时就定好了。** 比如用 Local 时，命令里的 `remefs://project/mailer/mon.md` 就是工作区里的 `project/mailer/mon.md`。终端二连上同一个服务后，不用再填 `workspace_dir`。

## 4. 终端二 · 验证服务 {#verify}

如果按第一步创建了 `.venv`，先在终端二激活它。使用其他环境时，换成对应的激活命令。

```bash
source .venv/bin/activate
reme health_check
```

看到 `healthy` 表示各组件已启动。再发两条不会改动笔记的命令，分别验证 ReMe Shell 和 Python 沙箱。

```bash
reme shell cmd="echo Hello from ReMe"
reme python code="print(6 * 7)"
```

两条命令应依次输出以下内容。

```text
Hello from ReMe
42
```

至此，服务和客户端都已就绪。可以保持服务运行，在终端二继续[体验记忆](./quick_start.md)，或查看[接入你的 Agent](./quick_start_agent.md)。

## 服务管理与排查

在终端一按 Ctrl+C 停止服务。笔记保留在所选存储中，切换后端不会自动迁移数据。重启时回到原目录，重新执行[启动命令](#start)。如果换了启动目录，给 `workspace_dir` 传入原工作区的绝对路径。

::: details 如何升级 ReMe？

通过 pip 安装的用户可以在停止服务后升级，再重新启动。

```bash
python -m pip install --upgrade "reme-ai[core]"
```

:::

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
