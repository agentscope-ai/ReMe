# 数据采集

采集器要回答两个问题。下次从哪里继续读？助手要引用的原话存在哪儿？[核对一轮采集](./connector.md#check)时，先分清这两个位置。

| 位置 | JSONL 来源 | SQLite 来源 |
| --- | --- | --- |
| 来源游标 | Codex、Claude Code 日志中的字节偏移 | OpenClaw 或 Hermes 每个会话的记录序号 |
| 工作区证据 | 副本 `messages.jsonl` 的行号 | 转换后同样用副本中的行号 |

图中按 JSONL 来源举例。交付之后由[收件箱](./inbox_scheduling.md)跟踪处理进度。[屏幕截图](#screen-capture)单独保存。

![采集器记住日志读到哪里，每个 Agent 分别记录自己处理到了哪里](../figure/reme5/pipeline.svg)

## 从哪一行开始读

[默认预设](../../reme/builtin/config/default.yaml)在启动时和之后每分钟检查获准读取的日志。首次扫描从已有文件末尾开始（`start_at=end`），重启后优先沿用有效游标。需要导入历史时，见[采集会话](./connector.md#history)。

[JSONL 采集器](../../reme/plugins/context/components/connector/harness/base_jsonl.py) 把配置的本机目录交给 Rust。[目录扫描器](../../engine/src/watcher/scanner.rs)发现文件变化，[JSONL 读取器](../../engine/src/watcher/jsonl.rs)按完整记录返回数据。客户端刚写完半行时，等待后续内容补齐，避免把不完整 JSON 当成消息。

首次扫描期间如果日志发生变化，ReMe 会在接收新消息前核对已保存的历史边界。如果日志被截短或重新格式化，导致边界无法核实，只有该文件会暂停采集。把原日志恢复到原路径并保留游标，下次扫描时即可继续。

[SQLite 采集器](../../reme/plugins/context/components/connector/harness/base_sqlite.py)按会话读取已提交的记录。OpenClaw 使用 `transcript_events.seq`，Hermes 使用 `messages.id`。首次从末尾开始时，采集器记下已有会话的边界。如果用户已经提问、助手稍后才回答，采集器会把提问和回答一起交给收件箱。

换库或截尾后，ReMe 会核对最近八条用户和助手消息的身份。即使新消息复用旧序号和时间戳，仍可通过消息 ID 区分。如果换入的副本暂时只包含原历史的前半段，采集器会保留原来的起点。首次采集要记录的会话较多时，采集器会分页保存进度，全部写完后一起生效。如果无法确认共同历史的边界，采集器会暂停该会话，避免把旧轮次投进收件箱。

删除完整的一轮对话后，后面未变化的历史轮次仍会跳过。如果只删除回答却保留提问，ReMe 会暂停该会话，避免把新回答配给旧问题。改写后新旧消息交错，或可见消息复用首次扫描时保存的尾部消息 ID，也会暂停该会话。

修改 Hermes 会话的工作目录只影响新轮次，已采集消息的身份保持不变。在 Hermes 撤回尚未回答的问题后，采集器不会把下一条回复归到已撤回的问题下。

Hermes 压缩会话后，如果保留的原行和副本具有相同的 UID、角色、时间和正文，采集器按原位置读取该消息。已结束的历史仍被排除，尚未回答的问题可以接续。

### 遇到损坏的记录怎么办？

确认日志属于哪个会话后，采集器会逐条检查 JSON 格式、Unicode 编码、非有限数值和数据库字段类型。如果坏记录后面已有新数据，采集器会跳过坏记录，清除仍在等待回答的提问和未拼完的回复。下一轮完整问答可以正常进入收件箱。原始日志保持不变。警告会列出会话、本批跳过的记录数和第一条坏记录的位置。JSONL 记录的是该行结束后的字节偏移，SQLite 记录的是序号或消息 ID。

如果坏记录就在末尾，采集器会先提交它前面的正常记录，下次轮询时重试这条坏记录。原地修好这条记录后，原来的问答还能接上。游标一旦越过坏记录，重启不会自动补投受影响的轮次。JSONL 只写了半行时仍会等待换行。无法确认会话归属、[单条记录超限](./connector.md#recovery)、历史冲突或写入失败时，采集器会暂停处理受影响的来源。即使采集任务报告失败，其他会话仍可继续。

无法读取的会话游标会保留在原处。如果已排队的会话副本、元数据或附件目录暂时无法读取，收件箱会保留该会话的待处理记录，助手仍可读取其他会话。恢复原文件后，先让采集器核对副本，再重试处理。

## 一行日志不等于一轮对话

原始日志可能包含用户输入、中间进度、工具事件和最终回复。各个 Connector 分别解释客户端事件，再交给各自的[采集日志](../../reme/plugins/context/components/connector/harness/journal.py)。

| 来源 | 怎样识别结束 | 如何避免过早投递 |
| --- | --- | --- |
| [Codex](../../reme/plugins/context/components/connector/harness/codex.py) | 识别最终回复及任务完成事件 | 异步送达的提问即使标为 `final_answer`，也按中间消息处理 |
| [Claude Code](../../reme/plugins/context/components/connector/harness/claude_code.py) | 助手的结束原因为 `end_turn` 时产生最终回复 | 其他中间回复保留为进度 |
| [OpenClaw](../../reme/plugins/context/components/connector/harness/openclaw.py) | 助手的 `stopReason` 为 `stop` 且没有工具调用 | 跳过旁支和内部输入，与 `toolCall`、`toolUse` 或 `functionCall` 一起出现的文字只记为进度 |
| [Hermes](../../reme/plugins/context/components/connector/harness/hermes.py) | 助手正常结束或未标注结束原因，且没有工具调用 | 只读取可见的用户和助手消息正文，跳过子 Agent 和定时任务 |

Claude Code 会在日志中标记本地命令和任务通知。采集器按这些标记过滤消息，用户粘贴的命令示例仍会保留。

用户先发一张图，助手说“正在检查”并调用工具，用户又补充一句“只看右边”。等最终回复出现，收件箱才会收到这一轮的引用，包含最初的图片、中间进度、用户补充和最终回复。工具结果和隐藏推理不会写入副本。

## 工作区里保存了什么

| 相对路径 | 用途 |
| --- | --- |
| `resource/codex/s42/messages.jsonl` | 规范化后的消息，每行一条 |
| `resource/codex/s42/images/` | 只存放会话 `s42` 的图片 |
| `resource/codex/s42/meta.json` | 记录来自哪里、是哪一版，用来核对引用是否仍然有效 |
| `resource/codex/s42/cursor.json` | 已提交的来源读取位置，供下次轮询恢复 |

`ranges=[[8,10]]` 指副本的第 8 至 10 行，一轮对话可以有多段范围。文件被替换后，相同行号可能指向不同的话，所以[引用](../../reme/plugins/context/schema/session.py)还包含 `generation` 用来核对版本。

副本经过脱敏和长度限制。遇到省略标记，回到获准访问的原始日志核对关键数字。文字和图片按原顺序保留。通过校验的内嵌图片在同一会话内只保存一份。不同会话各自保留副本，清理时互不影响。外部图片链接、本机图片路径、音频、视频和文档只保留 `missing: true` 占位。采集器不会打开这些链接或路径。如果 Hermes 写入数据库时已把图片转成 `[screenshot]`，ReMe 只能保留这个标记。

## 中断后从哪里继续

[采集器](../../reme/plugins/context/components/connector/harness/journal.py)依次保存消息、投递引用、提交游标，无需等待模型。如果投递后还没保存游标就重启，收件箱会识别重放的引用，避免重复排队。

副本过期后，已生成的记忆仍会保留，原文引用却可能打不开。见[清理任务](../../reme/plugins/context/steps/cleanup_resource.py)和[保留期限](./connector.md#retention)。

下一步看[消息与调度](./inbox_scheduling.md)，了解同一轮对话为什么会在不同时间进入会话记忆和项目记忆。

## 截图的保存和去重 {#screen-capture}

屏幕采集默认关闭。[手动开启](./configuration.md#screen-capture)后，[采集器](../../reme/plugins/context/components/connector/screenshot.py)每 5 分钟比较每个显示器的画面。首次采集保存所有显示器的截图，之后只保存有变化的画面。例如，双屏中只有左屏变化时，右屏不会新增文件。

复用截图前会核对实际内容。缺失的截图会重新创建。如果同一路径已经变成目录或内容不同，采集会报错并保留现有文件。

截图保存在 `remefs://resource/screenshots/`。文件名是 PNG 内容的 SHA-256 值，相同内容共用一个文件。`cursor.json` 记录各显示器上次采集的哈希值，重启后可继续比较。

写入第一张 PNG 前，ReMe 会先检查图片和检查点更新的总大小是否超过写入限额。若图片已写入但采集中断，下次可以重试，已写入的截图仍会按期清理。

**截图保留原始画面，可能包含敏感信息。** [采集步骤](../../reme/plugins/context/steps/collection.py)不会把截图投递到 Context Agent 的收件箱。[截图存储](../../reme/plugins/context/components/resource_store/snapshot.py)会记录每张图最近一次出现的时间。即使画面没有变化，采集也会刷新该时间。默认只在下次[定时清理](./configuration.md#retention)时删除采集器自己创建且满 3 天未再出现的截图。采集前就存在的同内容文件即使被复用，也不会被清理。
