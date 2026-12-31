# 主动感知与提醒

周五发布的数据推迟到下周。如果你只跟踪日期，助手更新笔记就够了。如果周五要用它交报告，助手还有理由提醒你调整安排。

## 没有新对话，信息从哪里来？

以可选的 [Auto Finance 插件](../../plugins/auto-finance/README.md)为例。[插件配置](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml)将两个步骤放进同一个定时任务，默认每五分钟执行一次。

1. [Connector](../../plugins/auto-finance/src/reme_auto_finance/components/connector.py) 从配置的新闻和日历来源收集事件，把消息放进 `auto-finance` 收件箱。
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) 在准备输入时还会调用[行情采样器](../../plugins/auto-finance/src/reme_auto_finance/sources/market.py)。即使没有新消息，也会保留一次采样机会。采样结果和消息可以进入同一次运行，实际批次受输入大小限制。

[领域 Agent](../../reme/plugins/context/components/agent/plugin.py) 可以在 `plugin/auto-finance/` 更新摘要和主题。仅安装基础服务不会启动这个插件。开发自己的事件来源可参考[领域 Context Agent](./plugins/domain_context_agent.md)。

## 什么变化值得提醒？

下面是一种任务设计示例。具体取舍来自 Agent 的任务指令和当前证据。

| 收到的材料 | 长期记忆 | 提醒 |
| --- | --- | --- |
| 首次公布周五发布 | 记下日期、来源和待确认事项 | 用户没有要求跟踪时，可以只记笔记 |
| 另一家媒体重复同一日期 | 核对来源，保留有效结论 | 避免重复 |
| 官方确认推迟，影响周五报告 | 修订日期和适用条件 | 说明原计划、变化、影响和需要用户决定的事项 |
| 周五的报告任务已撤销 | 保留新的发布日期 | 检查是否需要撤销原来的待处理提醒 |

`auto-finance` 和 `remy` 各自管理收件箱。前者收到新闻和行情，后者收到后台助手主动提交的提醒。`auto-finance` 确认本批材料后，提醒仍然待处理，直到外部助手通过 `reminder_inbox` 将它标记为已读或发送方撤销它。

<a id="dedup"></a>

## 发送方如何查重和提交

只有[已授权的发送方](./reminder.md#roles)能用 [`reminder_outbox`](https://reme.agentscope.io/zh/prompts#tool/reminder_outbox)。[提交和撤销](../../reme/plugins/context/steps/reminder.py)时，系统会检查接收方和当前批次是否仍有效。

| 场景 | 参数 |
| --- | --- |
| 发送前查重，或提交超时后核对 | `{"action":"list","include_read_hours":24}` |
| 只看待处理提醒 | `{"action":"list"}` |
| 发送一条新提醒 | `{"action":"add","priority":"P1","content":"邮件服务版本 42 发布失败，当前仍运行旧版本。是否重新发布？"}` |
| 按返回的 ID 核对状态和回执 | `{"action":"list","notice_id":"NOTICE_ID"}` |
| 任务允许时撤销已失效的提醒 | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

- **查重。** `include_read_hours` 取 1 至 24，返回待办和窗口内按 `agent_read_at` 计的已读项。不能与 `status` 或 `notice_id` 同传。对照对象、影响和下一步，换了措辞的同一件事也只发一次。
- **选择优先级。** 优先遵守任务要求。紧急事项用 P0，能等用户决定的用 P1，约定的汇总用 P2。
- **处理超时。** `add` 立即提交。先查记录，确认缺失后按原文重试。

### 哪些重复由代码处理？

[收件箱](../../reme/plugins/context/components/inbox/reminder.py)按发送方和正文匹配。只要原记录仍是待办，就复用它。相同批次重试也会沿用原编号。批次标识取有序的引用 ID 列表，没有引用时取本次运行 ID。

跨批次查[归档](../../reme/plugins/context/components/inbox/reminder_archive.py)时，已读记录从处理时起算，撤销记录从接收时起算，24 小时内复用原记录。换了措辞仍需助手判断。

## 如何合并、替换或撤销提醒

例如，发布和重试都因数据库超时而失败，只需要用户做一次决定。

1. 保留一条已能说明情况的提醒。若没有，先提交合并后的消息。
2. 确认保留项的 `notice_id`、正文和状态。只有 `pending` 或 `read` 且内容完整时，才逐条撤销被替代的待办。超时先查列表。
3. 问题已解决时可直接撤销待办。若已送达的旧消息会误导用户，再发更正。接收方合并转达后，按原 ID 分别标记已处理的事项。

## 核对最终状态

在 `default` 服务上查看接收方的完整响应。

```bash
reme reminder_inbox action=list status=all --json
```

`pending` 表示待处理，`read` 和 `cancelled` 都是最终状态。是否送达、用户是否已读，分别看渠道回报的[两种回执](./reminder.md#receipts)。
