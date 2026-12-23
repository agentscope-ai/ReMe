# 常见问题

先把问题缩小到一步。例如，昨天的笔记今天搜不到，先用 `cat` 打开它。能打开就查搜索条件和索引。打不开就先查服务连到了哪里、数据放在哪儿。先别删索引、清空工作区或重装。

| 看到什么 | 先查哪里 |
| --- | --- |
| 连不上、端口占用、令牌错误 | [连接和身份验证](#connection) |
| Docker 显示运行中，外面却连不上 | [容器和端口](#docker) |
| 重启后像是一个空工作区 | [工作区和存储](#workspace) |
| 笔记在，搜不到 | [对照原文和索引](#search-check) |
| 有聊天记录，没出摘要 | [采集和整理进度](#session) |
| 提醒已读，用户没收到 | [检查回执](#delivery) |

<a id="connection"></a>

## 客户端能连接 ReMe 吗？

```bash
reme find_reme
reme health_check
reme version
reme help
```

若服务使用自定义端口，调用时也要传入对应的 `port=2444`。开启认证后，客户端应使用匹配的 `REME_API_TOKEN`。同一工作区只能由一个进程占用，切换预设前请停止原服务。

- `reme health_check` 返回 `healthy` 表示所有组件都已启动。若返回 `unhealthy`，运行 `reme health_check cli_json=true`，在 `metadata.health.components` 中查找 `is_started=false` 的组件。通过 MCP 调用只会看到状态。
- `reme version` 显示当前连接的服务端版本。升级后若版本未变，先核对连接的端口和正在运行的服务进程。
- `reme help` 每行列出一个可见的 Job。`cmd:string*` 表示字符串参数必填，`limit:integer=5` 表示省略时取 5。参数组合规则见[工具说明](https://reme.agentscope.io/zh/prompts#tool/search)。

如果缺少 `list_context`，先检查[启动预设](./configuration.md)。`file_system` 和 `default` 都提供这条命令，服务的 Job 授权列表可能进一步限制它。

如果 CLI 能运行某个命令而 MCP 中没有，先检查 [Job 的可见性和传输方式](./runtime.md)。`read_inbox` 仅供内部批次使用。上传、下载还需要授权的本地传输目录。

### 换了端口，怎么确认连对了？

假设服务用 `service.port=2444` 启动，下面三条都要指定 `port=2444`。`find_reme` 查的是本机可发现的实例。要检查容器或远程机器上的服务，直接向目标地址发请求。

```bash
reme health_check port=2444 cli_json=true
reme version port=2444
reme help port=2444
```

| 提示 | 怎么处理 |
| --- | --- |
| `reme already running` | 已有服务占着目标地址。新命令没有把新配置套到旧进程上。想换配置，先停原服务。 |
| `port 2333 occupied` | 先确认是谁在用。另开服务时，端口和工作区都要换，别直接结束不认识的进程。 |
| 连接被拒绝或超时 | 在服务所在机器上先测一次。本机也失败就看启动日志，只有远程失败再查监听地址、映射端口和网络。 |
| HTTP 401 | 已经连到了服务。确认客户端进程拿到了同一个令牌。改过环境变量后，重启仍在用旧值的客户端或 MCP 桥接进程。 |
| 能查版本，不能写文件 | 依次看 [Job 是否开放、目录权限和只读设置](./runtime.md)。换个令牌不会自动获得写权限。 |

## 容器里能连，宿主机连不上 {#docker}

沿用[部署示例](./deployment.md#docker-compose)的环境变量。在仓库根目录运行下面三条。如果服务反复退出，第二条可能无法执行，直接看第三条的日志。

```bash
docker compose --env-file "$REME_ENV_FILE" ps
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme
```

- `ps` 里若是 `127.0.0.1:2444->2333/tcp`，宿主机用 2444，容器内用 2333。默认其他机器无法直接连接。
- 容器里能查，宿主机返回 401，核对客户端是否读取了同一份令牌。只在宿主机导出变量，不会改变正在运行的容器。
- 提示 `/data` 读写失败，核对宿主机目录是否存在、挂载路径和 `REME_UID`、`REME_GID`。只给服务需要的目录授权。

## 启动时提示引擎缺少能力

在启动服务的 Python 环境中核对实际导入的模块、版本和特性。

```bash
python -c "import reme_engine as e; print(e.__file__, e.__version__, e.engine_info().supported_features)"
```

文件计算需要 `file_computation` 和 `resolved_limits`，会话采集还需要 `file_watching`。如果版本号相同但特性缺失，检查路径是否指向另一份安装。在干净环境按[安装指南](./installation.md)安装项目锁定的引擎，再启动服务。

## 重启后，笔记怎么全没了？ {#workspace}

1. 查服务端的启动目录。昨天从仓库里启动，今天从主目录启动，默认的 `.reme` 就是两个地方。客户端执行 `pwd` 看不到服务端的启动目录。
2. 对照[原来的存储设置](./file_system.md)。SQLite 要用原来的实例名。Docker 看实际映射到 `/data` 的目录。SSH 和 SFTP 要同时对上主机、账号和远端目录。
3. 找到原来的位置后，先停掉连错工作区的服务，再用正确配置启动。如果两个目录都写入过数据，[先把两份都备份](./backup.md#archive)，再逐份合并。

<a id="search-check"></a>

## 文件能读，为什么搜不到？

用[演示笔记](./quick_start.md#notes)分别测试直接读取、原文匹配和排序检索。

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout
```

| 现象 | 下一步 |
| --- | --- |
| 直接读取失败 | 核对服务工作区、路径拼写和读权限。客户端路径和服务端 URI 可能指向两台不同的机器。 |
| `healthy` 但关键词检索提示 `Index rebuilding` | 运行 `reme health_check show_metadata=true`。若 `health.components.keyword_index.default.index_ready=false`，先用 `grep` 查原文，等索引就绪后再检索。 |
| 能匹配到原文，但检索为空 | 检查文件是否在索引覆盖的 Markdown 目录内，等待一次刷新。若持续为空，查看服务日志。 |
| 写回时版本冲突 | 重新读取最新版本，合并后再试。重跑多文件脚本前，先确认哪些写入已经完成。 |
| 链接图缺少一条边 | 检查笔记里是否有指向可索引文件的相对 Markdown 链接。普通文本中的行号不会形成链接。 |

如果 `grep` 能找到 `timeout`，试着只搜它所在的项目。周二笔记里写的是 `timed out`，可以改用 `accepted` 排除措辞差异。`resource/` 里的会话副本不在默认笔记检索范围内。

```bash
reme search query=accepted path=remefs://project/mailer
reme health_check cli_json=true
```

<a id="session"></a>

## 会话还没有概览

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_agent action=list_projects
```

1. **没有会话。** 核对[监听目录和文件名模式](./connector.md)。新建的 Watcher 默认从日志末尾开始，请在启动后完成一轮新对话。
2. **还没有摘要。** 检查 `auto_memory` 的 `enabled`、`has_pending` 和 `running`。没有值得记录的内容时，处理成功也可以不生成摘要。反复失败时检查模型设置和日志，避免公开会话正文或密钥。
3. **没有匹配项目。** 将日志里记录的工作目录与[项目根目录](./project_memory.md)比较。多个路径命中时取最深的一项。项目已绑定也可能尚未生成概览。
4. **只有手写笔记。** 直接读文件或运行 `reme search`。会话列表只收录可读、非空的会话摘要。

**会话摘要有了，项目摘要仍然空着？** 默认项目助手按项目分别等，攒够 5 条输入，或最早一条等满 1 小时才具备开始条件。先确认聊天时的工作目录已经绑定，别把会话日志目录当作项目目录。详见[项目检查步骤](./project_memory.md#verify)。

**没有 `manage_agent` 命令？** 如果启动时选了 `file_system`，能查旧摘要，但不会自动整理新对话。需要[配置模型并启动上下文服务](./quick_start_context.md)。

<a id="delivery"></a>

## 收件箱有提醒，为什么我没收到通知？

运行 `reme manage_reminder action=list status=pending`。有些事件只值得记录。检查发送方任务和收件人配置。如果提醒已在待处理列表中，继续检查[负责通知的个人助手](./reminder.md)。

按提醒编号查一次，把 `NOTICE_ID` 换成真实值。默认列表只显示待处理项，已读和已撤销的记录要按编号或状态查。

```bash
reme manage_reminder action=list notice_id=NOTICE_ID
```

`agent_read_at` 说明接收助手处理过了，`delivered_at` 说明渠道回报已送达，`user_read_at` 才是用户已读回执。后两项为空时，先查客户端有没有接入通知渠道，渠道能不能提供[相应回执](./reminder.md)。

## 需要反馈问题时 {#report}

仍未解决时，可到 [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) 提交 `reme version`、所用预设、脱敏后的复现步骤、预期和实际结果。

贴出一条能复现的最短命令，说明本机还是容器、用哪种存储、上面哪一步开始不符合预期。把真实项目名和路径换成示例值。不要上传整个工作区、`.env`、令牌或私人聊天记录。
