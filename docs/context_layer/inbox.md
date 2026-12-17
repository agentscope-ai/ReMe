# Inbox · 领取任务和处理提醒

任务输入不分等级。只有交给个人助手的提醒分 P0、P1、P2。每个实例独立收件、去重、保存进度，换聊天 Session 不影响积压。

```text
BaseComponent
└── BaseInbox                         收件人绑定、文件访问、持久化和唤醒
    ├── BatchInbox                    任务收件箱的抽象基类，负责领取和确认
    │   ├── HarnessInbox              按实例选批，每批最多 5 轮完整问答
    │   └── MessageInbox              普通 dict，默认逐条处理
    └── ReMeInbox                     向 Remy 或第三方 PA 提供 P0 / P1 / P2 提醒
```

<a id="batch"></a>

## 1. 一个任务批次的生命周期

| 操作 | 执行者 | 何时算成功 |
| --- | --- | --- |
| `put` | Watcher 或消息接入程序 | 输入持久化后才回执。任务仍未完成 |
| `take` | [准备阶段](./agent.md#prepare) | 开启时从 `ready` 选一批，处理期间仍留在原处 |
| [read_inbox()](./tool.md#read-inbox) | 本次执行的 Agent | 返回固定的 `items`。Harness 逐项给出来源和读取提示，普通消息保留原始 dict。重复调用不换批 |
| `ack` | 运行时 | AgentWrapper 正常完成后从 `ready` 移走本批，记入 `acked`。失败、中断或等待时保留 |

<a id="grouping"></a>

### HarnessInbox 怎样选批

**一轮只投递一次，领取时可以合批。** [Watcher](./harness_watch.md#delivery) 传入 `harness`、`session_id` 和整轮的 `ranges`。`put` 核对原文代次，按起始行找到已结束的轮次，只有全部行号区间完全匹配才接收。已在 `ready` 或 `acked` 的轮次不重复入队。

`take` 按[配置](./config.md#config)选最早就绪的组，按组内就绪顺序取 1–5 个完整轮次。上限按整批计算。没有分组时，直接取最早就绪的 1–5 轮。详见[五轮对话示例](./agent.md#project-filter)。

| 实例 | `group_by` | 一次领取的范围 |
| --- | --- | --- |
| `auto_memory` | `[harness, session_id]` | 一个会话，可以跨工作目录 |
| `dream_global` | `[]` | 不分组，允许跨 Harness、会话和工作目录 |
| `project_context_agent` | `[working_directory]` | 逐轮匹配项目后，取同一工作区的轮次，可以跨 Harness 和会话 |

例如，Agent 开始处理第 1–8 行后，又收到第 9–12 行。`read_inbox()` 仍只返回第 1–8 行的[读取提示](./tool.md#read-inbox)。成功后仅移走第 1–8 行，第 9–12 行留给下次处理。

**MessageInbox** 接收可序列化的 dict。外部调用 `put()` 默认逐条处理。[Finance Watch](./plugin.md#finance) 通过 `collect_connector_step` 指定 `inbox`，一次处理一页。每个来源的最新游标和未处理页在 `inbox.json` 一起保存。未确认前暂停该来源的拉取，确认后移除本页正文。

| 来源 | 去重与恢复 |
| --- | --- |
| 财联社 MCP | 按来源和快讯 ID 去重。相同标题、不同 ID 可各自保留 |
| 自定义 SSE | 跳过心跳，合并多行，按事件 ID 恢复。没有稳定 ID 或无法补拉时报告缺口 |
| RSS / Atom 经 MCP 接入 | 用 `guid`、`id` 或稳定原文链接定位条目，用版本或正文摘要区分修订。列表未变化可跳过，不能只凭发布时间判重 |

<a id="reminders"></a>

## 2. ReMeInbox 接收个人提醒

例如一条快讯先进入 `news_agent` 的任务箱。只有值得通知用户时，任务才通过 [manage_reminder](./tool.md#manage-reminder) 写入绑定的个人收件箱。确认快讯不会改变提醒状态。

| 提醒等级 | 默认展示策略 | 例子 |
| --- | --- | --- |
| P0 | 立即尝试提醒，尊重用户授权和免打扰设置 | 用户明确要求 BTC 跌破指定价格马上通知 |
| P1 | 在合适的空闲时机展示 | 实验失败，需要用户决定是否重跑 |
| P2 | 留在收件箱，按计划汇总 | 晚间新闻摘要 |

- 发起者按收件人、发起者和 `dedup_key` 去重。`add` 创建 `pending`，`cancel` 只作废自己尚未处理且未发出的提醒，重放不会恢复已作废记录。
- 接收助手串行处理自己的提醒。`list` 不锁定或改变状态，展示前复核有效性。`mark_read` 只表示助手已处理。渠道确认送达后，接入程序调用 `await inbox.record_receipt(notice_id, "delivered")`。收到用户已读回执时传 `"user_read"`。重复回执保留首次时间，模型工具无权设置这两个时间。
- 提醒不走 `take / ack`。发送结果未知时先核对，避免重复通知。多个助手需要相同提醒时分别投递。

<a id="storage"></a>

## 3. 文件和恢复

三条预置流程各用一份 `remefs://agents/{name}/inbox.json` 记录进度。对话正文留在 [resource/](./workspace.md#remefs)，收件箱只记引用。

### `auto_memory/inbox.json`

| 字段 | 记什么 | 例子 |
| --- | --- | --- |
| `ready` | 待处理的完整轮次，按就绪顺序排列 | 第 1–23 行一次入队，处理期间仍保留 |
| `acked` | 每个会话、每份原文已处理的行号区间，用来去重 | 处理成功后记下第 1–23 行 |

例如会话 `abc` 的第 1–3 行已经处理完，第 4–6 行还在等处理。以下用 `g1` 表示这份原文的代次，防止同名文件被替换后读错内容。

```json
{
  "ready": [
    {
      "session_key": "codex/abc",
      "generation": "g1",
      "turn_id": "t2",
      "ranges": [[4, 6]],
      "working_directory": "/work/ReMe2",
      "completed_at": "2026-12-16T10:03:12+08:00"
    }
  ],
  "acked": {"codex/abc/g1": [[1, 3]]}
}
```

**为什么不能只记最后一行？** 同一会话的第 1–2、5–6 行属于项目 A，第 3–4 行属于项目 B。先处理 A 后，`acked` 记录 `[[1, 2], [5, 6]]`，中间的 B 仍在 `ready`。处理完 B 才合并成 `[[1, 6]]`。

**文件会一直变大吗？** 连续处理时，每份会话原文只需一段进度。按[默认清理规则](./harness_watch.md#retention)，原文最后追加 90 天后，确认没有积压才删除原文，同时移除对应的 `acked`。会话数和积压没有硬上限。

空字段可以省略。下面两类收件箱另存消息或提醒正文，每条一个文件。

### `news_agent/inbox/m_042.json`

```json
{
  "message_id": "m_042",
  "source": "feed_adapter",
  "dedup_key": "cls:flash-42",
  "received_at": "2026-12-16T10:03:13+08:00",
  "message": {
    "source": "cls",
    "id": "flash-42",
    "title": "示例公司公布新一期业绩",
    "text": "财报摘要已发布。",
    "published_at": "2026-12-16T10:03:12+08:00"
  }
}
```

### `remy/inbox/n_007.json`

这里以额外配置的 `release` 主题为例。[reminder_skill](./skill.md#reminder) 示例中的提醒已由助手处理并送达，尚未收到用户已读回执，此时无法撤销。

```json
{
  "notice_id": "n_007",
  "source": "dream_release",
  "dedup_key": "reme-run-42-failed",
  "received_at": "2026-12-16T10:03:14+08:00",
  "priority": "P1",
  "title": "ReMe 发布验证有 3 项测试失败",
  "content": "自动重试后仍有 3 项失败，发布已暂停。要重跑这 3 项测试吗？",
  "context_refs": ["remefs://dream_global/release/OVERVIEW.md"],
  "status": "read",
  "agent_read_at": "2026-12-16T10:04:00+08:00",
  "delivered_at": "2026-12-16T10:04:01+08:00",
  "user_read_at": null
}
```

### 重启与并发

1. 同一收件箱串行提交。新文件按稳定键条件创建，更新用 FileSystem 的 `expected_version`，冲突后重读合并。消息和提醒每条一份文件，不假设跨文件事务。
2. 重启后先读[实例开关](./agent.md#lifecycle)。开启时直接从 `ready` 继续。已写成果和提醒按业务键去重。
3. 不清理尚有待处理引用的会话正文。原文退役后旧代次不能读到同名新文件。消息与提醒另按收件记录保留策略处理。
