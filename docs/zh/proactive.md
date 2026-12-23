# 主动感知与提醒

原定周五发布的数据推迟到了下周。助手应该改一下笔记，还是马上告诉你？

如果你只想跟踪发布日期，改好笔记就够了。如果你周五要用这份数据交报告，助手还得提醒你及时调整安排。**记下变化和发出提醒，是两件事。**

## 没有新对话，信息从哪里来？

以可选的 [Auto Finance 插件](../../plugins/auto-finance/README.md)为例。[插件配置](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml)将两个步骤放进同一个定时任务，默认每五分钟执行一次。

1. [Connector](../../plugins/auto-finance/src/reme_auto_finance/connector.py) 从配置的新闻和日历来源收集事件，把消息放进 `auto-finance` 收件箱。
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/agent.py) 在准备输入时还会调用[行情采样器](../../plugins/auto-finance/src/reme_auto_finance/market.py)。即使没有新消息，也会保留一次采样机会。采样结果和消息可以进入同一次运行，实际批次受输入大小限制。

[领域 Agent](../../reme/components/context_agent/plugin.py) 可以在 `plugin/auto-finance/` 更新摘要和主题。仅安装基础服务不会启动这个插件。开发自己的事件来源可参考[领域 Context Agent](./plugins/domain_context_agent.md)。

## 什么变化值得提醒？

下面是一种任务设计示例。具体取舍来自 Agent 的任务指令和当前证据。

| 收到的材料 | 长期记忆 | 提醒 |
| --- | --- | --- |
| 首次公布周五发布 | 记下日期、来源和待确认事项 | 用户没有要求跟踪时，可以只记笔记 |
| 另一家媒体重复同一日期 | 核对来源，保留有效结论 | 避免重复 |
| 官方确认推迟，影响周五报告 | 修订日期和适用条件 | 说明原计划、变化、影响和需要用户决定的事项 |
| 周五的报告任务已撤销 | 保留新的发布日期 | 检查是否需要撤销原来的待处理提醒 |

这条路径有两个收件箱。`auto-finance` 收到供模型判断的材料，`remy` 收到供个人助手处理的提醒。消费第一份材料不会自动在第二个收件箱产生记录。

## 谁能提交、撤销和确认？

[提醒工具](../../reme/steps/inbox/manage_reminder.py)按调用身份提供不同操作。发送方必须配置接收方、获准使用 `manage_reminder`，并在提交或撤销前读完本批必需输入。内置的 `auto-dream` 也可以使用这项能力。

| 操作 | 发送方 | 接收方 |
| --- | --- | --- |
| `list` | 查看自己发送的提醒 | 查看绑定收件箱中的提醒 |
| `add` | 提交新提醒 | — |
| `cancel` | 撤销自己仍在等待处理的提醒 | — |
| `mark_read` | — | 确认已处理 |

**同一件事会提醒两次吗？** 同一个助手发来一模一样的文字，只要上一条还没处理，[收件箱](../../reme/components/inbox/reme_inbox.py)就会沿用那条记录。已经处理或撤销的提醒，通常还会查重 24 小时。已读的从处理时算起，撤销的从收到时算起。同一件事换了个说法，仍要靠助手判断。

如果是同一批材料重试，[提醒工具](../../reme/steps/inbox/manage_reminder.py)会按顺序用这些材料的引用 ID 认出这一批。没有引用时，就用本次运行的 ID。重新运行，ID 也会变。

## 写入收件箱是否代表通知送达？

在使用 `default` 的服务上，接收方可以只读检查当前待办和历史。列表为空也可能只是尚无提醒。

```bash
reme manage_reminder action=list
reme manage_reminder action=list status=all
```

`pending` 表示接收 Agent 尚未处理。它执行 `mark_read` 后，状态变成 `read` 并记录 `agent_read_at`。发送方只能将自己的待处理提醒改为 `cancelled`。这两种结束状态都会进入[归档](../../reme/components/inbox/reminder_archive.py)。

**接收 Agent 已读、渠道送达、用户已读是三件事。** 后两项由可信的渠道适配器分别记录 `delivered_at` 和 `user_read_at`。归档后仍可补记回执，撤销也无法收回已送达的消息。要把提醒发到聊天窗口或系统通知，需要接入相应客户端。具体操作见[主动提醒](./reminder.md)。
