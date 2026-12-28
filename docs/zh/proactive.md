# 主动感知与提醒

周五发布的数据推迟到下周。如果你只跟踪日期，助手更新笔记就够了。如果周五要用它交报告，助手还有理由提醒你调整安排。

## 没有新对话，信息从哪里来？

以可选的 [Auto Finance 插件](../../plugins/auto-finance/README.md)为例。[插件配置](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml)将两个步骤放进同一个定时任务，默认每五分钟执行一次。

1. [Connector](../../plugins/auto-finance/src/reme_auto_finance/components/connector.py) 从配置的新闻和日历来源收集事件，把消息放进 `auto-finance` 收件箱。
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) 在准备输入时还会调用[行情采样器](../../plugins/auto-finance/src/reme_auto_finance/sources/market.py)。即使没有新消息，也会保留一次采样机会。采样结果和消息可以进入同一次运行，实际批次受输入大小限制。

[领域 Agent](../../reme/plugins/context_agent/components/agent/plugin.py) 可以在 `plugin/auto-finance/` 更新摘要和主题。仅安装基础服务不会启动这个插件。开发自己的事件来源可参考[领域 Context Agent](./plugins/domain_context_agent.md)。

## 什么变化值得提醒？

下面是一种任务设计示例。具体取舍来自 Agent 的任务指令和当前证据。

| 收到的材料 | 长期记忆 | 提醒 |
| --- | --- | --- |
| 首次公布周五发布 | 记下日期、来源和待确认事项 | 用户没有要求跟踪时，可以只记笔记 |
| 另一家媒体重复同一日期 | 核对来源，保留有效结论 | 避免重复 |
| 官方确认推迟，影响周五报告 | 修订日期和适用条件 | 说明原计划、变化、影响和需要用户决定的事项 |
| 周五的报告任务已撤销 | 保留新的发布日期 | 检查是否需要撤销原来的待处理提醒 |

这条路径有两个收件箱。`auto-finance` 收到供模型判断的材料，`remy` 收到供个人助手处理的提醒。消费第一份材料不会自动在第二个收件箱产生记录。

<a id="dedup"></a>

## 谁能提交、撤销和确认？

[提醒 Job](../../reme/plugins/context_agent/steps/reminder.py) 分成发送方的 `reminder_outbox` 和接收方的 `reminder_inbox`。发送方需要绑定接收方、具备工具权限，并在提交或撤销前读完本批必需材料。

| 操作 | 发送方 | 接收方 |
| --- | --- | --- |
| `list` | 查看自己发送的提醒 | 查看绑定收件箱中的提醒 |
| `add` | 提交新提醒 | — |
| `cancel` | 撤销自己仍在等待处理的提醒 | — |
| `mark_read` | — | 确认已处理 |

[收件箱](../../reme/plugins/context_agent/components/inbox/reme.py)按发送方和正文查重。相同正文复用待办。[归档记录](../../reme/plugins/context_agent/components/inbox/reminder_archive.py)的 24 小时窗口，已读从处理时算，撤销从接收时算。换了措辞的同一事件由助手判断。

重试同一批材料时，工具按顺序使用引用 ID 标识批次。没有引用时使用本次运行的 ID。

## 写入收件箱是否代表通知送达？

写入只代表有一条 `pending` 待办。接收助手确认后变为 `read`，原发送方撤销后变为 `cancelled`。两种结果都会[归档](../../reme/plugins/context_agent/components/inbox/reminder_archive.py)。

在 `default` 服务上查询包含历史记录的完整响应，对照每条提醒的状态和回执。

```bash
reme reminder_inbox action=list status=all --json
```

桌面或聊天通知需要客户端接入。是否送达、用户是否已读，分别看渠道回报的[两种回执](./reminder.md#receipts)。
