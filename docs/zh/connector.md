# 采集会话

ReMe 支持 Codex、Claude Code、OpenClaw 和 Hermes。ReMe 从你选定的目录读取新消息，等一轮对话结束后交给后台助手整理。采集本身无需安装 Skill。要让聊天助手主动查询笔记，再看[接入你的 Agent](./quick_start_agent.md)。

## 选好要读的目录 {#start}

先[配置整理对话的模型](./quick_start_context.md#model)。**所选目录里的会话内容可能发给这个模型。** 如果只想手写和查询笔记，启动 `reme start config=file_system` 就够了。

默认采集 Codex 和 Claude Code。OpenClaw 和 Hermes 需要单独启用。ReMe 要能从运行服务的机器上读到日志。客户端在远程开发机上运行时，先确认文件究竟写在哪台机器上。

| 客户端 | 默认目录 | 从这里往下找哪些文件 | 环境变量 |
| --- | --- | --- | --- |
| Codex | `~/.codex/sessions` | `*/*/*/rollout-*.jsonl` | `REME_CODEX_SESSIONS` |
| Claude Code | `~/.claude/projects` | `*/*.jsonl` | `REME_CLAUDE_PROJECTS` |
| OpenClaw | `~/.openclaw/agents` | `*/agent/openclaw-agent.sqlite` | `REME_OPENCLAW_AGENTS` |
| Hermes | `~/.hermes` | `state.db` | `REME_HERMES_HOME` |

[启动](./quick_start_context.md#start)时，**只修改 Codex 或 Claude Code 的 `root`，另一个来源仍然启用。** 只采集 Codex 时加 `jobs.connector-harness.watch_claude.enabled=false`，只采集 Claude Code 时加 `jobs.connector-harness.watch_codex.enabled=false`。

例如，用 AgentScope 整理指定目录里的 Codex 对话。

```bash
reme start config=default_as jobs.connector-harness.watch_claude.enabled=false \
  components.connector.connector-harness.local_codex.settings.root=/data/codex/sessions
```

如果日志在 `/data/codex/sessions/2026/06/01/rollout-demo.jsonl`，根目录填到 `sessions` 这一层。命令行参数优先于环境变量。更换来源时请使用新工作区，避免沿用旧目录的读取进度。

## 启用 OpenClaw 和 Hermes {#sqlite}

**OpenClaw 和 Hermes 默认关闭。** 设置目录只决定从哪里读取。要开始采集，请选一条命令启动服务。如果服务已经在运行，请先停止原服务。

::: code-group

```bash [加上 OpenClaw]
reme start jobs.connector-harness.watch_openclaw.enabled=true
```

```bash [加上 Hermes]
reme start jobs.connector-harness.watch_hermes.enabled=true
```

```bash [四个来源都开启]
reme start jobs.connector-harness.watch_openclaw.enabled=true jobs.connector-harness.watch_hermes.enabled=true
```

```bash [只采集 OpenClaw 和 Hermes]
reme start jobs.connector-harness.watch_codex.enabled=false jobs.connector-harness.watch_claude.enabled=false \
  jobs.connector-harness.watch_openclaw.enabled=true jobs.connector-harness.watch_hermes.enabled=true
```

:::

前三条命令保留默认的 Codex 和 Claude Code 采集。只采集 OpenClaw 或 Hermes 时，选最后一条，删掉不需要的那个 `enabled=true` 参数。也可以[把开关写进 YAML](./configuration.md#roots)。

`components.connector.connector-harness.local_openclaw.settings.root` 指向包含各个 Agent 的 `agents` 目录。ReMe 读取每个 Agent 的常规 SQLite 库，给会话编号加上 Agent 名。例如 `main.s42` 和 `work.s42` 会分别保存。归档 JSONL、隐身库和 PostgreSQL 不在采集范围内。

`components.connector.connector-harness.local_hermes.settings.root` 指向一个包含 `state.db` 的 Hermes 配置目录。使用其他配置时，启动前设置 `REME_HERMES_HOME`。例如 `REME_HERMES_HOME=/data/hermes/profiles/work`。两个来源都只读已提交的记录，首次运行默认跳过已结束的历史轮次。需要历史时，把对应组件的 `start_at` 设为 `beginning`，参见[导入历史](#history)。

## 使用 Skill 时会采集什么？ {#skill-input}

ReMe 保留用户的请求和助手的回答。各来源按自己的日志格式区分用户输入和自动附带的说明。采集不会改写客户端日志或已保存的会话副本。

| 来源 | 处理方式 |
| --- | --- |
| Codex | 排除标记为 `skills.selected_skill_instructions` 的 Skill 说明和标记为 `multi_agent.subagent_notification` 的子 Agent 通知。保留用户输入的命令、粘贴的文字和同一消息里的补充要求。标记缺失或与内容块数量不符时保留原文。 |
| Claude Code | 保留能匹配到本轮请求编号的 `claude -p` 输入，在消息上标记 `turn_origin: "sdk"`。程序也可以发起这类请求。自动附带的 `isMeta` 说明和任务通知仍会跳过。 |
| Hermes | 截断前从完整的 Skill 消息中提取命令和参数，保留自动加载后的用户输入和图片顺序。用户指令开始后，即使末尾有 `[Runtime note: …]` 也会保留，因为它可能是用户引用的原文。无法识别的消息保留原文。 |
| OpenClaw | 跳过工具结果、内部系统消息和跨会话消息。作为普通用户文本保存的内容会保留。 |

一轮对话结束后，Codex 主助手收到子 Agent 通知时，进度和补充回答仍保存在原会话中。如果用户追问，新的记忆任务从第一条可见的用户消息开始，到最终回答结束。没有新的用户输入就不投递任务。已投递的行号范围保持不变。

## 完成一轮对话，分三步检查 {#check}

等服务启动完成，再打开客户端聊一轮。例如，“42 号邮件已经送达，但客户端报了超时。帮我列出重试前需要核对的两件事。”等助手给出最终答复。默认每分钟检查一次新日志，整理和索引还需要时间。

在终端二依次执行。根据来源，把第一条里的 `codex` 换成 `claude_code`、`openclaw` 或 `hermes`。

```bash
reme shell cmd="ls remefs://resource/codex | head -n 5"
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

| 检查什么 | 怎么看结果 |
| --- | --- |
| 读到日志了吗？ | 第一条只抽看几个文件名，顺序不代表新旧。第一次没有目录时，核对上表的层级、读权限和客户端有没有写入新日志。 |
| 助手接手了吗？ | `has_pending` 表示有输入在等，`running` 表示正在处理。两项都是 `false` 也可能已经处理完了。 |
| 写出摘要了吗？ | 找到对应的 `harness` 和 `session_id`，读 `summary`。没找到时，按[来源筛选或翻页](./context.md#list-context)，再查[助手状态](./manage_agent.md#status)。 |

如果对话还停在工具执行、等待确认或中途提问，先等这一轮真正结束。看到采集文件只说明有内容落盘，助手还需要收到完整的一轮才能整理。

![采集器记录日志读到哪里，每个助手分别确认处理进度](../figure/reme5/pipeline.svg)

## 昨天的对话为什么没进来？ {#history}

首次扫描默认跳过已结束的轮次（`start_at=end`）。尚未结束的轮次仍能接上后续回复。ReMe 会保存首次扫描的边界，重启后沿用各会话的进度。如果游标丢失或损坏，采集只会暂停受影响的会话。

**OpenClaw 和 Hermes（SQLite）。** 如果已跳过的消息有稳定的 ID（OpenClaw 的 `id` 或 Hermes 的 `message_uid`），即使客户端把它重新写到同一会话的新位置，ReMe 也不会把它送入收件箱。遇到 ID 冲突时，ReMe 只暂停该会话的采集。

**Codex 和 Claude Code（JSONL）。** 日志被替换后，ReMe 会重新核对轮次和消息。游标会分别记录最近 64 条已跳过消息的摘要，更早的消息只保留一个顺序摘要。ReMe 可以从已授权的原日志重新核对更早的消息 ID。分页重读相同历史或再次追加旧消息时，收件箱不会重复收到这条消息。如果较早的消息发生变化，或文件在核对完成前就已结束，采集器会暂停该文件。排查时请同时保留原日志和游标。

要从头导入获准处理的历史记录，建议用新工作区，单独准备允许读取的目录，保留上表里的子目录结构。只导入 Codex 历史时，把下面的内容保存为 `history.yaml`，替换 `root`。先用少量会话试跑，历史越多，模型调用也可能越多。

```yaml
extends: default
components:
  connector:
    connector-harness.local_codex:
      settings:
        root: /data/approved/sessions
        start_at: beginning
jobs:
  connector-harness.watch_claude:
    enabled: false
```

先停止占用同一端口的服务。要改为只导入 Claude Code，把 `local_codex` 换成 `local_claude`，`root` 改为获准读取的项目日志目录，同时把 `watch_claude` 换成 `watch_codex`。

```bash
reme start config=history.yaml workspace.root=./history-workspace
```

## 日志目录暂时不可用或 JSONL 单行超限怎么办？ {#recovery}

Codex 和 Claude Code 的日志目录不存在时，采集任务返回 `source_ready=false`。目录恢复后优先沿用已有游标。使用 `start_at=end` 且来源尚未初始化时，ReMe 会记住首次发现目录缺失的时间，重启后仍有效。目录出现时，最后修改时间不晚于该时刻的文件按历史日志处理。如果文件系统能确认目录本身在那时已经存在，首次看到的内容都按历史处理。若挂载盘的时间戳不可靠，或断开期间日志仍会更新，请在启动前先挂载日志目录。

Codex 和 Claude Code 只采集配置路径当前指向的真实目录。原目录被移走并在原址重建后，ReMe 会自动切换到新目录，丢弃尚未提交的旧目录记录。若该路径被换成符号链接，采集会暂停并返回 `source_ready=false`。恢复真实目录后，采集会从已保存的位置继续。

JSONL 每条记录默认最多 **20 MiB（20,971,520 字节），包含换行符**。回放遇到更大的记录时，该文件会暂停，其他会话可以继续采集。查看 `failed_files` 和警告中的文件名。

1. 核对这条记录的大小和内容。调高上限会增加内存开销。
2. 保持工作区、日志根目录和其他设置不变，只调高受影响来源的 `max_record_bytes` 并重启。例如，记录不超过 24 MiB 时，在原启动命令后加上 `components.connector.connector-harness.local_claude.settings.max_record_bytes=25165824`。Codex 使用 `local_codex`。
3. 检查文件是否恢复采集，回复是否仍归入原来未结束的轮次。保留原始日志、基线和游标文件。删除游标无法重新导入历史对话。

如果会话副本已经写入，元数据保存却中断，收件箱会保留之前排队的轮次。采集器从原始日志重放并核对尚未提交的内容后，才会恢复投递。

<a id="retention"></a>

## 会话副本保留多久？

客户端的日志仍留在原处。每个会话在 `remefs://resource/<harness>/<session_id>/` 下独立保存。查看 `messages.jsonl` 可读到处理过的消息，`images/` 存放本会话的图片。脱敏可能漏掉敏感信息，启动前仍要确认目录范围。

默认每条用户消息最多保留 **2,000 个字符**，超长时保留开头和结尾各 1,000 个字符。助手的进度和最终回复每条最多保留 1,000 个字符，超长时保留首尾各 500 个。按脱敏后的文本计数，省略提示另计。为某个来源设置正整数 `max_message_chars` 时，该来源的所有角色共用这个上限。更改只影响新采集的消息。

[默认配置](../../reme/builtin/config/default.yaml)每天凌晨 3 点运行[清理任务](../../reme/plugins/connector_harness/components/store/cleanup.py)。进行中的会话和收件箱里还有待处理输入的会话会暂缓清理。图片默认从最近一次被消息引用起保留 7 天。原文默认从最后修改起保留 90 天，到期时连同剩余图片一起清理。保留 `cursor.json` 和 `meta.json`，以便继续采集并识别失效的引用。已有摘要和笔记不受影响。清理中断后，ReMe 会保留旧副本的标识，直到所有收件箱都清除了对应的确认记录。下一次清理完成后，该会话可继续采集。

清理 Codex 或 Claude Code 会话副本前，ReMe 会在游标中保存已处理的消息数量和顺序摘要。客户端替换日志后，采集器先核对这段历史，再投递新轮次。历史内容被改写或缺失时，只暂停该文件的采集。用相同内容的副本替换日志不会恢复已过期的消息或图片。

首次保存会话前，ReMe 会检查已知的写入大小限制，并在 `meta.json` 里登记将要新建的文件。首次写入游标失败时可以重试。如果游标已保存，随后清除临时标记失败，ReMe 会报告错误，下次轮询从已保存的游标继续。即使原始日志已被移走，清理任务也会按上述期限删除本次生成、内容仍匹配的副本。预先存在的文件、用户改写的内容和收件箱仍需使用的证据会保留。

向已有会话追加消息时，ReMe 先在 `meta.json` 中登记要新建的附件。即使写入中断，重试仍以此前已提交的正文和游标为核对依据。重放后，新附件仍会按期清理，原先已有的同内容文件会保留。

想看一轮对话怎么识别，见[数据采集](./data_collection.md)。要接入自己的日志格式，见 [Harness Connector](./plugins/harness_connector.md)。
