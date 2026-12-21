# 主动提醒

使用 `default` 预设时，获授权的 Agent 可以把值得关注的变化写入集中提醒收件箱。例如 [Auto Finance](./plugins/auto-finance.md) 可以在提醒正文中注明来源，供 Personal Agent 后续读取。

## 接收方如何处理提醒

CLI 和公开的 MCP 工具使用接收方身份。省略 `action` 默认执行 `list`，列出待处理提醒，优先级高的在前，同级按接收时间从早到晚排列。查询不会改变状态。只有需要回顾全部历史时才传 `status=all`。

```bash
reme manage_reminder action=list
reme manage_reminder action=list status=read
reme manage_reminder action=list status=cancelled
reme manage_reminder action=list status=all
reme manage_reminder action=list notice_id=NOTICE_ID
```

将 `NOTICE_ID` 换成返回的 `notice_id`。按 ID 查询不受默认待处理筛选限制，最多返回一条记录。可再传 `status` 筛选，不匹配时返回 `[]`。处理完成、合并或确认无需转达后，逐条执行 `reme manage_reminder action=mark_read notice_id=NOTICE_ID`。仍需核实或需要重试的提醒保持待处理。

## 发送方如何查重和提交

只有已绑定接收方并获授权的 Agent 可以提交和撤销提醒。发送方只能看到自己的记录。下面是 `reme_manage_reminder` 的调用参数。

| 场景 | 参数 |
| --- | --- |
| 发送前查重，或提交超时后核对 | `{"action":"list","include_read_hours":24}` |
| 只看待处理提醒 | `{"action":"list"}` |
| 发送一条新提醒 | `{"action":"add","priority":"P1","content":"邮件服务版本 42 发布失败，当前仍运行旧版本。是否重新发布？"}` |
| 按返回的 ID 核对状态和回执 | `{"action":"list","notice_id":"NOTICE_ID"}` |
| 任务允许时撤销已失效的提醒 | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

1. **先查一次。** 本批有值得提醒的事件时，用 `include_read_hours` 查全部待处理提醒和最近 1 至 24 小时内接收 Agent 已处理的提醒。按 `agent_read_at` 计算时间，不包含已撤销记录，不能与 `status` 或 `notice_id` 同传。
2. **对照变化。** 比较对象、事件、影响和下一步，也检查本批刚发的内容。同一件事换了措辞或来源就跳过。时间窗口只影响查询，待处理提醒不会自动过期。出现实质进展、事件再次发生或用户要求定期汇总时，写明新事实或本次周期。
3. **选择优先级。** 任务指定优先级时按任务执行。用户要求立即提醒或延误会造成损失时用 P0。重要但能等用户空闲时决定的事项用 P1。用户要求的汇总用 P2，合并相关进展。
4. **提交一次。** `add` 立即提交。`content` 写成可直接转达的完整消息，先说结果，再说明影响和下一步。超时后先查近期记录，确认未提交且仍有必要时才按原文重试。

同一发送方重复提交相同正文时，系统会返回已有的待处理提醒或最近 24 小时内处理的原记录，修改优先级不会另发一条。同一批输入原文重试也会复用原记录，已撤销的提醒不会被重新激活。措辞不同的重复事件由 Agent 判断。

## 如何合并、替换或撤销提醒

只有原发送方能撤销自己的 `pending` 提醒。任务另有撤销限制时，遵守任务要求。`read` 和 `cancelled` 都是最终状态，重复执行已经成功的操作会返回原记录。

例如，版本 42 发布失败、自动重试失败各有一条待处理提醒。后来确认两次失败都由数据库连接超时引起。如果用户只需决定一次是否重试，可以这样整理。

1. **检查现有内容。** 若已有一条说全了，保留它。否则先提交合并后的提醒 `{"action":"add","priority":"P1","content":"邮件服务版本 42 发布和重试均因数据库连接超时而失败，当前仍运行旧版本。连接恢复后是否重新发布？"}`。
2. **确认保留哪一条。** 核对返回的 `notice_id`、正文和状态。提交超时、失败或返回 `cancelled` 时先保留旧提醒。只有确认新提醒处于 `pending` 或 `read`，且覆盖旧事项，才继续。
3. **逐条撤销。** 只对被替代的旧 ID 调用 `{"action":"cancel","notice_id":"OLD_ID"}`，跳过保留的 ID。如果接收方已处理其中一条，就保留该条历史，继续核对其余提醒。中途失败时重新查待处理列表，避免重复提交合并内容。

问题已解决且无需用户继续处理时，可以只撤销旧提醒。若原通知已送达，撤销无法收回通知。旧信息可能误导用户时，再发一条简短更正。

接收方也可以把相关提醒合并转达一次，再按原 ID 逐条标记已读。若只处理了部分事项，其余仍保留待处理状态。

## 如何判断是否送达

`pending` 只表示接收 Agent 尚未处理。即使渠道已经送达或用户已经读过，发送方仍能撤销这条待办。撤销保留已有和后续到达的渠道回执，状态保持 `cancelled`，不会重新进入待处理列表。

| 回执 | 含义 | 谁来记录 |
| --- | --- | --- |
| `agent_read_at` | 接收 Agent 已读，状态变为 `read` | 接收方执行 `mark_read` |
| `delivered_at` | 通知已送达 | 可信渠道适配器 |
| `user_read_at` | 用户已读 | 可信渠道适配器 |

例如，`status=read` 而 `delivered_at` 为空时，只能确认接收 Agent 已读。系统通知和聊天推送需要客户端另行接入。[提醒收件箱](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/inbox/reme_inbox.py)分别保存这三种回执。

![需要关注的变化进入个人助手收件箱](../figure/reme5/reminders.svg)

## 提醒存在哪里？

默认接收方将待处理提醒保存在 `remefs://agents/remy/inbox.json`。执行 `mark_read` 或 `cancel` 后，系统将提醒移入同目录下的 `archive/`。历史记录按提醒 ID 分组写入 JSONL 文件，后续送达和用户已读回执追加到对应组。重启后查询待办无需遍历历史。

`recent.json` 缓存最近已处理的提醒 ID、发送方和处理时间。查重时按需读取对应的归档记录。索引丢失或过期时从归档恢复。查询单条记录优先使用 `notice_id`，全量历史查询受文件系统读取上限约束。

归档中断后，查询只读取已有记录。重试同一条提醒的 `mark_read` 或 `cancel` 可以完成归档，其他提醒无需等待。提交新提醒时，系统会根据单文件大小、读取和写入上限为回执预留空间。容量不足时，先处理已有提醒，再按原文重试。

## 何时值得提醒？

以发信故障为例。重复出现同一条超时日志只需保留证据。如果验证发现重复投递已影响上线，且需要人决定是否暂停，才有理由提醒。如需提供证据，在正文中附上接收方可读的路径。见 [`manage_reminder`](./prompts.md#tool/manage_reminder)。
