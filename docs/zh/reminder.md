# 主动提醒

使用 `default` 预设时，获授权的 Agent 可以把值得关注的变化写入集中提醒收件箱。例如 [Finance Watch](./plugins/finance-watch.md) 可以在处理新消息时附上证据，供 Personal Agent 后续读取。

```bash
reme manage_reminder action=list status=pending
```

从返回结果中选择一条，确认处理后再执行 `reme manage_reminder action=mark_read notice_id=实际ID`。标记表示接收 Agent 已读。消息送达和用户已读由上层客户端分别记录。

创建提醒需要发送方身份、去重键和消息。重复提交同一来源的同一事件时使用相同的去重键。只有原发送方才能撤回自己的提醒。系统通知和聊天推送需要接收端另行接入。

![需要关注的变化进入个人助手收件箱](../figure/reme5/reminders.svg)

## 何时值得提醒？

以发信故障为例。重复出现同一条超时日志只需保留证据。如果验证发现重复投递已影响上线，且需要人决定是否暂停，才有理由提醒。按事件生成稳定的 `dedup_key`。正文说明影响和需要做的决定，`context_refs` 只引用收件人可读的证据。见 [reminder_skill](./reference/skills.md)。
