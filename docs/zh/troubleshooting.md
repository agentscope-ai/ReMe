# 常见问题

先定位失败的那一步。笔记搜不到时，先读原文，再查索引。保留工作区和现有数据。

| 看到什么 | 先查哪里 |
| --- | --- |
| 启动时报 `engine_dependency` | [检查引擎能力](#engine) |
| 连不上、端口占用、令牌错误 | [连接和身份验证](#connection) |
| Docker 显示运行中，外面却连不上 | [容器和端口](#docker) |
| 重启后像是一个空工作区 | [工作区和存储](#workspace) |
| 笔记在，搜不到 | [对照原文和索引](#search-check) |
| 有聊天记录，没出摘要 | [采集和整理进度](#session) |
| 提醒已读，用户没收到 | [检查回执](#delivery) |

<a id="connection"></a>

## 客户端能连接 ReMe 吗？

在启动目录运行以下命令。第一条只查询当前工作区的本地守护进程。如果启动时指定了工作区，请沿用相同的参数，例如 `reme daemon status workspace.root=.reme-shell-demo/second`。后面三条查询客户端连接的服务。

```bash
reme daemon status
reme health_check --json
reme version
reme help
```

- 先看 `reme daemon status` 返回的 `url`，再核对它的 `worker_id` 和健康检查里的 `answer.worker_id` 是否一致。`answer.ready` 为 `true` 时，工作进程已就绪。
- 如果 `state` 为 `failed`，查看服务日志。默认路径是 `.reme/logs/<instance>/app.log`，其中 `<instance>` 是 `reme daemon status` 返回的实例名。指定 `workspace.root` 时，日志默认跟随工作区。
- 缺命令时核对[预设](./configuration.md)和 [Job 可见范围](./runtime.md)。CLI 可用的命令未必会出现在 MCP 中。

### 换了端口，怎么确认连对了？

服务用 `service.port=2444` 启动时，可用 `reme health_check --url http://127.0.0.1:2444` 验证连接。要让后续客户端命令都使用这个地址，在终端二设置 `export REME_URL=http://127.0.0.1:2444`。

| 提示 | 怎么处理 |
| --- | --- |
| `ERROR already_running` | 该工作区已有同名实例。仅换端口仍会冲突。复用原服务，或给第二个服务另选工作区和端口。 |
| `ERROR daemon_unavailable` | 当前工作区找不到守护进程。核对启动目录、`workspace.root` 和实例名。连接远程服务时直接用 `--url` 检查。 |
| 日志里有 `address already in use` | 端口被占用。先确认哪个进程在用，停止这次失败的启动，再用空闲端口重试。 |
| 连接被拒绝或超时 | 在服务所在机器上先测一次。本机也失败就看启动日志，只有远程失败再查监听地址、映射端口和网络。 |
| HTTP 401 | 已经连到了服务。确认客户端进程拿到了同一个令牌。改过环境变量后，重启仍在用旧值的客户端。 |
| 能查版本，不能写文件 | 依次看 [Job 是否开放、目录权限和只读设置](./runtime.md)。换个令牌不会自动获得写权限。 |

## 容器里能连，宿主机连不上 {#docker}

先按[部署步骤](./deployment.md#docker-compose)检查 `ps`、容器内的 `health_check` 和最近的日志。

- `127.0.0.1:2444->2333/tcp` 表示宿主机连 2444，容器内连 2333，其他机器无法直接连接。
- 宿主机返回 401 时，核对两边的 `REME_TOKEN`。改动宿主机变量不会更新运行中的容器。
- `/data` 读写失败时，核对挂载目录和 `REME_UID`、`REME_GID`。

## 启动时提示引擎缺少能力 {#engine}

在启动服务的 Python 环境中核对实际导入的模块、版本和特性。

```bash
python -c "import reme_engine as e; print(e.__file__, e.__version__, e.engine_info().supported_features)"
```

[文件计算驱动](../../reme/plugins/file_system/components/file_system/engine.py)检查已配置的操作以及 `file_computation`、`resolved_limits`、`search_only_matching` 和 `jq_slurp`。即使版本号相同，也要确认加载路径。按[安装指南](./installation.md)在干净环境安装锁定的引擎，再验证[最小流式示例](./native_engine.md#head)。

## 重启后，笔记怎么全没了？ {#workspace}

1. 查服务端的启动目录。昨天从仓库里启动，今天从主目录启动，默认的 `.reme` 就是两个地方。客户端执行 `pwd` 看不到服务端的启动目录。
2. 对照[原来的存储设置](./file_system.md)。SQLite 要用原来的实例名。Docker 看实际映射到 `/data` 的目录。SSH 和 SFTP 要同时对上主机、账号和远端目录。
3. 找到原来的位置后，先停掉连错工作区的服务，再用正确配置启动。如果两个目录都写入过数据，先对比改动，再逐份合并。

<a id="search-check"></a>

## 文件能读，为什么搜不到？

用[演示笔记](./quick_start.md#notes)依次核对文件、原文匹配和项目内检索。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout path=remefs://project/mailer
```

| 现象 | 下一步 |
| --- | --- |
| `cat` 失败 | 核对工作区、文件路径和读权限 |
| `grep` 没找到 | 检查拼写。周二写的是 `timed out`，可改搜 `accepted` |
| `Index rebuilding` | 重建期间用 `grep` 直接查源文件 |
| 只能用 `grep` 找到 | 核对[索引范围和刷新状态](./memory_search.md#refresh)。默认检索不含 `resource/` 里的会话副本 |
| 缺少引用关系 | 检查是否有指向可索引文件的 [Markdown 链接](./memory_search.md#links) |
| 写入冲突 | 先检查 `changed_paths`，读回原文并合并，只重试未完成的改动 |

<a id="session"></a>

## 会话还没有概览

`file-system` 能查已有摘要。要自动整理新对话，请[启动上下文服务](./quick_start_context.md#start)。

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_project action=list
```

1. **没有新输入。** 检查[日志目录](./connector.md#check)，启动后完成一轮新对话。
2. **有日志，没摘要。** 查看 `auto_memory` 的[处理状态](./manage_agent.md#status)和[模型错误](./model_config.md)。处理成功也可能没有值得写入的内容。手写笔记请直接[搜索](./memory_search.md)。
3. **只有会话摘要。** 按[项目检查步骤](./project_memory.md#verify)核对对话时的工作目录、绑定和等待条件。

<a id="delivery"></a>

## 收件箱有提醒，为什么我没收到通知？

将 `NOTICE_ID` 换成[收件箱](./reminder.md#review)里的编号，按编号也能查到已读和已撤销的提醒。

```bash
reme reminder_inbox action=list notice_id=NOTICE_ID
```

`read` 表示助手已处理。要确认用户是否收到，检查客户端通知渠道及[送达和用户已读回执](./reminder.md#receipts)。

## 需要反馈问题时 {#report}

在 [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) 提供服务版本、预设、运行环境、存储方式、最短复现命令、预期和实际结果。替换真实项目名和路径，勿上传工作区、`.env`、令牌或私人对话。
