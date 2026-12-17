# Harness Watch · 从原生日志到会话引用

[目标配置](./config.md#config)中的 `watch_codex` 和 `watch_claude` 共用 [`HarnessWatchStep`](./code.md#step-layout)，由它调用对应的 `BaseHarnessAgentWatcher`。Watcher 只读已授权的本地 Codex、Claude Code 日志，不调用模型。原文只保存一份，轮次完成后分别投给已启用的任务。用户在对话中上传的图片属于消息附件，独立截图由[可选插件](./plugin.md#daily)另行获取。

<a id="session"></a>

## 1. 定位会话

在同一份 ReMeFS 中，`harness + session_id` 唯一定位会话。**每个会话一份原文、一份私有 Cursor 和一份私有会话记录。** 下文的原文指 `resource` 中的采集副本，每行对应一条消息，用 `turn_id` 关联同一轮。路径段经安全编码后用 `RemePath` 校验。

```text
remefs://resource/codex/
├── abc.jsonl
├── abc.cursor.json
├── abc.session.json
├── def.jsonl
├── def.cursor.json
└── def.session.json
```

- 同一 Harness 的独立会话必须使用不同 ID。发现无关日志占用同一会话键时停止写入并报冲突，避免混写原文和进度。不同 Harness 可以复用同一 ID。
- 切换目录仍追加到同一文件。三条流程都能读取每轮的原始工作目录，供 [Dream Project](./agent.md#project-filter) 和[上下文索引](./code.md#context-index)匹配项目。

<a id="messages"></a>

## 2. 怎样识别一轮问答

| 规则 | Codex | Claude Code |
| --- | --- | --- |
| 原生目录 | `~/.codex/sessions/*/*/*/rollout-*.jsonl` | `~/.claude/projects/*/*.jsonl`，只读主会话 |
| 会话与路径 | 从 `session_meta` 取会话 ID 和初始 `cwd`，按对应的 `turn_context.cwd` 更新 | 从发起本轮的用户记录读取 `sessionId` 和 `cwd`，排除侧链和元消息 |
| 轮次标识 | 优先使用原生 `turn_id` | 缺少原生轮次 ID 时，使用发起本轮的用户消息 UUID，结合消息关联恢复所属轮次 |
| 消息合并 | 同一轮优先看原生消息 ID。缺少 ID 时按角色、阶段和内容匹配不同渠道的记录，每条记录每个渠道只匹配一次 | 通过 `parentUuid` 追溯发起问题的用户消息，在该轮内按消息 ID 合并分片，按 `apiBlockIndex` 排序。工具结果可用于追溯，不开启新轮次 |
| 完成判断 | 识别 `final_answer` 和 `task_complete`。两处重复的最终文本只写一次，同一轮只完成一次 | 合并完整回复后识别 `stop_reason=end_turn`。`tool_use` 仍属于进行中的轮次 |

**Codex 去重。** 同一个消息 ID 被重复上报只保留一份。两个不同 ID 即便同文也都保留。没有 ID 时，同一渠道连续两次收到「继续」仍保留两次。两个渠道各自的第一条进展如果内容不同，也都保留。

**Claude Code 交错回复。** 用户先在 ReMe 提问 A，再在 Axon 提问 B。A 的回复即使晚到，也沿父消息和工具记录找到 A，沿用 A 的工作目录。未结束的轮次和分片保存在会话进度里，重启后继续关联。缺少父消息时，先用已知回复 ID 找分片。没有关联线索且只有一轮进行中时才归入该轮，归属不明的回复跳过。

以会话 `abc` 为例。前 3 行是已结束的 `t1`，第 4 行是切换到 `/work/Axon2` 后发起的 `t2`，还在等回复。

```jsonl
{"session_id":"abc","turn_id":"t1","message_id":"m1","timestamp":"2026-12-16T10:00:00+08:00","working_directory":"/work/ReMe2","role":"user","content":[{"type":"text","text":"看看图里的会话是怎么存的？"},{"type":"data","media_type":"image/png","path":"remefs://resource/images/ab12.png"}]}
{"session_id":"abc","turn_id":"t1","message_id":"m2","timestamp":"2026-12-16T10:00:05+08:00","working_directory":"/work/ReMe2","role":"assistant","phase":"commentary","content":[{"type":"text","text":"我先核对一下扫描和分批逻辑。"}]}
{"session_id":"abc","turn_id":"t1","message_id":"m3","timestamp":"2026-12-16T10:00:32+08:00","working_directory":"/work/ReMe2","role":"assistant","phase":"final_answer","content":[{"type":"text","text":"这份方案为每个会话单独保存一个 JSONL 文件。"}]}
{"session_id":"abc","turn_id":"t2","message_id":"m4","timestamp":"2026-12-16T10:01:00+08:00","working_directory":"/work/Axon2","role":"user","content":[{"type":"text","text":"两个 Agent 怎么分别收件？"}]}
```

- **消息。** 原生日志一行可能只是一个事件。合并分片后保留文本、图片、角色和阶段，跳过内部推理和用量统计。按原生 ID 或稳定的事件位置去重，不能按文字判重。`working_directory` 记录本轮开始时的有效目录，未知填 `null`。保留来源时间，不用采集时间代填。
- **长消息。** 按整条消息的脱敏文本计算 `max_message_chars`，多个文本块共用上限。默认保留前后各 500 个字符，超过时在中间插入省略提示。例如 8000 个字符会标出 `…[已省略 7000 个字符]…`，并记录 `omitted_chars: 7000`。用截取前的消息摘要值 `message_sha256` 核对重放。图片、身份字段、时间和目录照常保存。原生日志保持不变，副本无法回查省略的文字。
- **附件。** 只处理授权消息中的图片字节。校验大小和格式后按 SHA-256 去重，先保存图片再写引用。拿不到图片就标明缺失，不能按消息里的任意路径或 URL 取图。纯图片消息也保留，文本脱敏不覆盖图片。
- **工作区路径。** Dream Project 选批时从 JSONL 读取每轮的 `working_directory`。[Auto Memory 文件头](./context_agent/auto_memory.md#input) 的 `working_directories` 是去重后的路径列表，供会话查询使用。
- **图片引用。** [`read_inbox()`](./tool.md#read-inbox) 按本批获准的行号从 JSONL 读取目录和图片路径。图片按出现顺序去重，只为仍可读的附件生成 `reme_view_image.path`。
- **活动。** Watcher 在私有的 `*.session.json` 中保留当前原文代次、最近可信的 `SessionActivity` 时间和最近消息时间，供 [`context_index`](./code.md#context-index) 重建。开始、等待、心跳、中断等活动只更新最新状态，缺失或过期记为未知。提交后通知索引刷新该会话。仅有活动时不新增消息、不投递轮次、不改写概览。静默、轮询结束、工具输出都不能证明问答完成。

<a id="delivery"></a>

## 3. 一轮结束后投递一次完整引用

Watcher 向各订阅实例投递完整轮次。收件箱只看[投递时的开关](./agent.md#lifecycle)。每次 `HarnessInbox.put` 的消息只有以下三个字段。各实例[独立收件和选批](./inbox.md#grouping)，可从多次投递中领取轮次。

```json
{"harness":"codex","session_id":"abc","ranges":[[1,3]]}
```

| 输入 | 投递规则 |
| --- | --- |
| 一轮包含第 1–3 行和第 7–9 行 | 一次投递 `[[1,3],[7,9]]`，不包含中间其他轮次的消息 |
| 两轮分别有 12 行和 11 行 | 按结束顺序投递两次，每轮一条引用 |
| 单轮 23 行 | 一次投递 `[[1,23]]`。读取正文时再按大小[分段](./tool.md#read-inbox) |
| 投递时 Dream-Global 已关闭 | 该实例跳过本次投递，其他实例照常收件 |

<a id="cursor"></a>

## 4. Cursor 和恢复

**每个 Cursor 只保存一个源文件的最新读取位置。** 例如 `abc` 又聊了 100 轮，Watcher 只覆盖 `abc.cursor.json`，`def.cursor.json` 保持不变。每份 Cursor 大小基本固定，总空间随会话数增长。

Watcher 通过 ReMeFS 按版本写入 `remefs://resource/codex/abc.cursor.json`。下例用来源根目录和相对路径定位原件，直接复用 [Rust 的单文件进度](../../rust/src/watcher/cursor.rs)。其中 `offset` 是原生日志中完整一行结束后的字节位置，和会话 JSONL 的行号无关。

```python
progress = {
    "root": str(root.resolve()),
    "path": chunk.path.as_posix(),
    "cursor": json.loads(chunk.cursor_at(offset)),
}
```

**什么时候推进？** Watcher 先保存附件和消息。遇到轮次完成事件，等各目标 Inbox 都保存了该轮应收的行号范围，再推进 Cursor。某个 Inbox 首次收件失败时，该会话停在完成事件之前，其他会话继续。Cursor 写入成功后才调用 Rust `ack`，无需等待 Agent 处理完成。

| 如果在这里退出 | 重启后怎么做 |
| --- | --- |
| `t1` 已写入第 1–3 行，只有 Dream Project 收到 | 从旧位置重读，按消息 ID 核对原文尾部，避免重复追加。Dream Project 去重，Auto Memory 补收 |
| 第 4 行已写入，`t2` 还在等回复 | 从原文尾部和原生日志还原本轮。未合并的消息分片随解析状态写入会话私有记录，重启时从已提交的位置继续 |
| 收件箱已收到整轮，Cursor 尚未提交 | 重放仍投递整轮，已在 `ready` 或 `acked` 的轮次不重复入队 |

**如何续读？** 重启时按授权的来源根目录汇集各会话 Cursor，在内存中组装 [Rust checkpoint](./code.md#watcher-restore)。已有进度优先。首次从末尾开始也要找回进行中的轮次。

**首次扫描中途重启怎么办？** 使用 `start_at: end` 时，Watcher 会先把启动时各份日志的末尾位置和签名写入来源目录下的私有 `baseline.json`，例如 `remefs://resource/codex/baseline.json`。尚未扫描的日志沿用这次记录的位置，跳过此前已结束的轮次。停机期间追加的对话和新建的日志仍会采集。各份日志的进度保存到会话后，Watcher 会清理这份临时记录。

**日志异常怎么办？** 半行等补齐，坏行或超限只暂停当前文件。截断或替换后会重新检查原来的末尾位置和签名。如果该位置已不存在或内容不匹配，就从头读取新内容，按消息身份去重。切换来源根目录不能套用旧进度。

<a id="retention"></a>

## 5. 清理和待定项

[`reconcile_indexes`](./config.md#config) 在定时校验后执行 [`cleanup_resource_step`](./code.md#step-layout)。启动时只校验索引。`image_ttl_days` 控制图片保留天数，`session_ttl_days` 控制会话原文保留天数。各自可设为正整数或 `null`，后者表示关闭该类清理。清理范围限于 Watcher 保存的副本，删除前复核授权、版本和 `mtime`，无法确认就跳过。

| 对象 | 建议保留规则 |
| --- | --- |
| 图片 | 最后一次新增引用起 7 天。读取或重试不续期。过期后保留消息行，提示附件不可用 |
| 会话原文 | 最后追加起 90 天。未完成轮次、待投递和积压会保留整份文件。删除原文时一并清理各收件箱里对应的 `acked` 记录。原文过期时保留 Auto Memory 文件头中的目录列表 |
| Cursor | 原文过期后仍保留最后的源位置，避免重复导入。只有确认来源已退役且无待恢复任务时，才可删除对应 Cursor |
| 会话私有记录 | 保留最近活动和消息时间用于恢复排序。追加原文沿用同一代次，过期后再次写入时分配新代次。[Shell](./tool.md#shell) 回查时校验保存的代次，旧引用不能读取同名新文件 |

默认从末尾开始，工具调用和结果不写入正文。中断时保留可见消息，不投递未完成的轮次。
