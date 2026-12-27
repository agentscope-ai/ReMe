# 主动提醒

版本发布失败，需要你决定是否重试。后台助手可以把这件事写进收件箱。要在桌面或聊天工具收到通知，还需客户端接入通知渠道。

## 先看有没有事要处理 {#review}

启动[上下文服务](./quick_start_context.md#start)，在终端二查看待办。列表按优先级排序，同级先到先列。查询不会改变状态。

```bash
reme reminder_inbox action=list
```

`[]` 表示没有待办。读完 `content`，记下 `notice_id`。**处理完再标记已读**，把 `NOTICE_ID` 换成实际编号。

```bash
reme reminder_inbox action=mark_read notice_id=NOTICE_ID
reme reminder_inbox action=list notice_id=NOTICE_ID
```

第二条应返回 `status=read`。默认列表会隐藏这条记录。超时后先按编号核对，也可以按状态查历史。

```bash
reme reminder_inbox action=list status=read
reme reminder_inbox action=list status=cancelled
reme reminder_inbox action=list status=all
```

## 哪些助手能发提醒？ {#roles}

| 身份 | 能做什么 |
| --- | --- |
| CLI、HTTP 或公开的 MCP 工具 | 作为接收方查询、标记已读，不能手动提交或撤销 |
| 获授权的后台助手 | 只查自己的记录，提交新提醒，撤销自己尚未处理的提醒 |
| 通知渠道 | 把消息送到用户手上，按实际情况记录送达和用户已读 |

[默认配置](../../reme/builtin/config/default.yaml)只给 `auto-dream` 配了提醒工具，接收方是 `remy`。[插件](../../plugins/auto-finance/README.md)也可配置发送方。发送方须读完本批要求的材料，才能提交或撤销。

<a id="receipts"></a>

## 如何判断是否送达

`status=read` 只说明接收助手已处理。判断用户是否收到，要分别看[收件箱](../../reme/plugins/context_agent/components/inbox/reme.py)里的三种回执。

| 回执 | 含义 | 谁来记录 |
| --- | --- | --- |
| `agent_read_at` | 接收 Agent 已读，状态变为 `read` | 接收方执行 `mark_read` |
| `delivered_at` | 通知已送达 | 可信渠道适配器 |
| `user_read_at` | 用户已读 | 可信渠道适配器 |

`delivered_at` 为空时，先确认客户端是否接入通知渠道、渠道是否提供回执。即使已送达，只要状态仍是 `pending`，原发送方仍可撤销。撤销会保留已有和后续的回执，无法收回已发出的通知。

![需要关注的变化进入个人助手收件箱](../figure/reme5/reminders.svg)

## 发送方如何查重和提交

下面是发送方调用 `reminder_outbox` 时的参数。

| 场景 | 参数 |
| --- | --- |
| 发送前查重，或提交超时后核对 | `{"action":"list","include_read_hours":24}` |
| 只看待处理提醒 | `{"action":"list"}` |
| 发送一条新提醒 | `{"action":"add","priority":"P1","content":"邮件服务版本 42 发布失败，当前仍运行旧版本。是否重新发布？"}` |
| 按返回的 ID 核对状态和回执 | `{"action":"list","notice_id":"NOTICE_ID"}` |
| 任务允许时撤销已失效的提醒 | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

- **查重。** `include_read_hours` 取 1 至 24，返回待办和窗口内按 `agent_read_at` 计的已读项。不能与 `status` 或 `notice_id` 同传。对照对象、影响和下一步，换了措辞的同一件事也只发一次。
- **选择优先级。** 优先遵守任务要求。紧急事项用 P0，能等用户决定的用 P1，约定的汇总用 P2。
- **处理超时。** `add` 立即提交。先查记录，确认缺失后按原文重试。查看[查重与撤销规则](./proactive.md#dedup)。

## 如何合并、替换或撤销提醒

例如，发布和重试都因数据库超时而失败，只需要用户做一次决定。

1. 保留一条已能说明情况的提醒。若没有，先提交合并后的消息。
2. 确认保留项的 `notice_id`、正文和状态。只有 `pending` 或 `read` 且内容完整时，才逐条撤销被替代的待办。超时先查列表。
3. 问题已解决时可直接撤销待办。若已送达的旧消息会误导用户，再发更正。接收方合并转达后，按原 ID 分别标记已处理的事项。

## 提醒存在哪里？

默认待办在 `remefs://agents/remy/inbox.json`。标记已读或撤销后，记录移入同目录的 [`archive/`](../../reme/plugins/context_agent/components/inbox/reminder_archive.py)。`recent.json` 可从归档重建。查单条记录优先用 `notice_id`，避免读取全部历史。

即使空的收件箱文件缺失，添加新提醒也会保留归档里的近期已读记录。同一批次重试沿用原编号。跨批次时，同一发送方的相同正文在 24 小时内复用原记录，已读从处理时算，撤销从接收时算，归档分页不影响查重。

## 何时值得提醒？

重复的超时日志可以留在笔记里。发现重复投递已影响上线，需要人决定是否暂停时，再[发出提醒](https://reme.agentscope.io/zh/prompts#tool/reminder_outbox)，写清影响和下一步。

## 遇到问题怎么查？

- **有摘要，没提醒。** 检查[哪个助手处理了输入](./manage_agent.md#status)。它可能没有发送权限，或判断无需打扰。
- **操作被拒绝。** 对照[调用身份](../../reme/plugins/context_agent/steps/reminder.py)和工作区权限。已读和已撤销是最终状态，不能互相切换。
- **归档中断。** 按编号核对后重试原操作。容量不足时先处理待办。
