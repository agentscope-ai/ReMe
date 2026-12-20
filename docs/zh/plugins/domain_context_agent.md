# 贡献领域 Context Agent

假设你正在跟踪一个经常修订的消息源。新消息值得存档吗？修订是否推翻了已有结论？用户此刻需要做决定吗？这些判断写在领域任务里，采集代码只负责提供证据。

## 跟随 Finance Watch 跑一轮

[插件清单](https://github.com/agentscope-ai/ReMe/blob/main/plugins/finance-watch/src/reme_finance_watch/plugin.yaml) 定义了每五分钟运行的私有任务 `run_finance_watch`。先看两个 Step 的先后顺序。

| 实现 | 一轮里的职责 |
| --- | --- |
| FinanceConnector | 获取新闻和日程变化，记录各来源位置和修订 |
| MessageInbox | 一起保存新闻、日历和读取位置，确认后移除已读页 |
| FinanceAgent | 每轮取一次 BTC、WTI 和金银行情，结合任务、笔记和本批消息决定是否写入或提醒 |

`collect_connector_step` 先采集，`run_context_agent_step` 再处理。笔记通过受限工具更新。领域任务可以使用 `record-skill` 和 `reminder_skill`，收件人由宿主配置绑定。

## 设计自己的任务

给任务写清证据来源、时效、记忆位置和提醒条件。以邮件故障为例，重复超时可以合并，已验证的重复投递需要更新记录，影响上线且需要决策时再提醒。使用稳定事件键，避免失败重试后重复提醒。

## 提交前验证

准备四组模拟输入，分别覆盖无新数据、只更新笔记、产生提醒和处理中断后重试。核对工作区文件与收件箱，确保不访问真实用户数据。参考[测试代码](https://github.com/agentscope-ai/ReMe/blob/main/plugins/finance-watch/tests/test_finance_watch.py)和[安装步骤](./index.md)。
