# 消息与调度

会话里已经有测试结果，项目摘要为什么没变？每个助手单独收消息、分组和确认。会话助手收到一轮就能处理，项目助手通常要多等几轮。

## 同一轮对话如何分发

[采集器](../../reme/plugins/connector_harness/components/watcher/journal.py)把完整轮次的引用交给各个启用的[收件箱](../../reme/plugins/connector_harness/components/inbox.py)。收件箱核对会话、版本和行号，跳过排队中或已确认的引用。假设 `codex/s42` 来自绑定到 `mailer` 的目录，三个去向如下。

[收件箱](../../reme/plugins/auto_memory/plugin.yaml)用 `settings.subscriptions` 选择来源。`connector-harness.*` 订阅所有内置会话来源。同时指定 `connector-harness.local_codex` 也只投递一份。关闭整理 Job 期间依旧收件，暂停助手期间不收新消息。移除插件会撤掉对应的订阅。

```text
codex/s42 · t7
├── auto_memory  → session/codex/s42/
├── auto-project → project/mailer/
└── auto-dream   → global/
```

## 收到消息后，什么时候运行？

[默认预设](../../reme/builtin/config/default.yaml)收到通知就唤醒[定时任务](../../reme/app/core/schedules/timer.py)，将一秒内的通知合并检查。没有通知时也会定期检查。能否开始整理取决于同一目录里的消息数和等待时间。

| Agent | 在哪个范围内累计 | 启动处理的条件 | 定时检查 |
| --- | --- | --- | --- |
| `auto_memory` | 同一来源、同一会话 | 有 1 条完整轮次引用即可 | 每 5 分钟 |
| `auto-project` | 同一绑定项目 | 满 5 条，或最早一条已等 1 小时 | 每分钟 |
| `auto-dream` | 全局目录 | 满 5 条，或最早一条已等 1 小时 | 每分钟 |

同一项目的两个会话分别有 3 条和 2 条引用，合计就能开始。不同项目分开等。项目助手分组时会确认并跳过未匹配项目的引用，事后绑定不会自动补投。

## 为什么领到五条消息，还会分成多批？

[收件箱](../../reme/plugins/context/components/inbox/batch.py)在开始处理时固定本轮清单，新消息留到下一轮。

- `min_items` 决定何时可以开始，按引用计数。
- `batch_size` 和 `batch_max_bytes` 决定一次给模型多少材料，默认最多 5 项或打包后 32 KiB，先达到哪项就先分批。

一轮长对话能拆成多项。单项超限会单独处理，必要时由 [InboxParts](../../reme/plugins/context_agent/components/agent/parts.py) 分段提供读取命令。如果某一批失败，或排在前面的材料暂时无法读取，剩余材料恢复后不用重新等到满 5 条。新到的材料单独排队。

## 哪些进度可以独立恢复？

采集游标、各助手的处理进度和已保存的笔记分别保留。[后台任务](../../reme/plugins/context_agent/steps/run.py)在模型完成且本批必读内容已读完后确认消费。若只有确认失败，[剩余重试](./context_agent.md#retry)只重做确认。

在 `default` 服务上检查项目助手、目录绑定和摘要。

```bash
reme manage_agent action=list agent_name=auto-project
reme manage_project action=list
reme list_context type=project project_name=mailer
```

`has_pending` 表示还有输入，`running` 表示正在处理。`list_context` 只显示已发布的摘要。

## 哪种情况值得继续查？ {#check}

若第一条在 10 点入队，第五条在 10 点 25 分到达，此时就可以处理。若一直只有四条，11 点才满足等待条件。之后还要等调度、模型和索引。迟迟没有变化时，查[助手状态](./manage_agent.md#status)、[模型错误](./model_config.md)和[摘要索引](./context.md#empty)。
