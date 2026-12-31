# 消息与调度

会话里已经有测试结果，项目摘要为什么没变？每个助手单独收消息、分组和确认。会话助手收到一轮就能处理，项目助手通常要多等几轮。

## 同一轮对话如何分发

[采集器](../../reme/plugins/context/components/connector/harness/journal.py)把完整轮次的引用交给各个启用助手的[收件箱](../../reme/plugins/context/components/inbox/harness.py)。收件箱核对会话、版本和行号，跳过排队中或已确认的引用。假设 `codex/s42` 来自绑定到 `mailer` 的目录，三个去向如下。

每个会话采集器用 `refs.recipients` 指定接收消息的助手。[默认预设](../../reme/builtin/config/default.yaml)中，`local_codex` 向 `auto_memory`、`auto_project` 和 `auto_dream` 投递。替换列表只影响该来源今后的投递，填 `[]` 即可只采集。关闭整理 Job 时仍可继续收件，暂停助手后不再接收新消息。排队期间，会话副本仍按[保留期限](./connector.md#retention)清理。

```text
codex/s42 · t7
├── auto_memory  → session/codex/s42/
├── auto_project → project/mailer/
└── auto_dream   → global/
```

## 收到消息后，什么时候运行？

[默认预设](../../reme/builtin/config/default.yaml)收到通知就唤醒[定时任务](../../app/src/core/schedules.py)，将一秒内的通知合并检查。没有通知时也会定期检查。能否开始整理取决于同一目录里的消息数和等待时间。

| Agent | 在哪个范围内累计 | 启动处理的条件 | 定时检查 | 定时计划与 Job |
| --- | --- | --- | --- | --- |
| `auto_memory` | 同一来源、同一会话 | 有 1 条完整轮次引用即可 | 每 5 分钟 | `record_memory` → `run_auto_memory` |
| `auto_project` | 同一绑定项目 | 满 5 条，或最早一条已等 1 小时 | 每分钟 | `record_project` → `run_auto_project` |
| `auto_dream` | 全局目录 | 满 5 条，或最早一条已等 1 小时 | 每分钟 | `record_dream` → `run_auto_dream` |

![同一项目满五条引用时可立即处理，只有四条时等到最早一条满一小时](../figure/reme5/batch.svg)

同一项目的两个会话分别有 3 条和 2 条引用，合计就能开始。不同项目分开等。项目助手分组时会确认并跳过未匹配项目的引用，事后绑定不会自动补投。

## 为什么领到五条消息，还会分成多批？

[收件箱](../../reme/plugins/context/components/inbox/batch.py)在开始处理时固定本轮清单，新消息留到下一轮。以下参数放在各后台助手的 `settings.inbox` 中。

- `min_items` 决定何时可以开始，按引用计数。
- `batch_size` 和 `batch_max_bytes` 决定一次给模型多少材料，默认最多 5 项或打包后 32 KiB，先达到哪项就先分批。

一轮长对话能拆成多项。单项超限会单独处理，必要时由 [InboxParts](../../reme/plugins/context/components/agent/parts.py) 分段提供读取命令。如果某一批失败，或排在前面的材料暂时无法读取，剩余材料恢复后不用重新等到满 5 条。新到的材料单独排队。

会话收件箱一次读取同一会话选中的轮次。合起来超过读取预算时，分批交付，第一次部分确认会记下本组的处理边界。单一会话读不下或分片清单过长时，先保留该会话的待办，其他会话可以继续。

准备批次时，收件箱会移除原文副本已过期或已删除的引用，不把它们记为已处理。同批还有有效材料时，只处理剩余材料。如果所有引用都已过期，本次返回 `skipped`，无需调用模型。暂时读取失败的引用留在队列中，稍后重试。

## 哪些进度可以独立恢复？

采集游标、各助手的处理进度和已保存的笔记分别保留。[后台任务](../../reme/plugins/context/components/agent/context.py)在模型返回 `completed` 且授权和输入校验通过后确认整批。漏读的内容不会自动补发。若只有确认失败，[剩余重试](./context_agent.md#retry)只重做确认。

在 `default` 服务上检查项目助手、目录绑定和摘要。

```bash
reme manage_agent action=list agent_name=auto_project
reme manage_project action=list
reme list_context type=project project_name=mailer
```

`has_pending` 表示还有输入，`running` 表示正在处理。`list_context` 只显示已发布的摘要。

## 哪种情况值得继续查？ {#check}

若第一条在 10 点入队，第五条在 10 点 25 分到达，此时就可以处理。若一直只有四条，11 点才满足等待条件。之后还要等调度、模型和索引。迟迟没有变化时，查[助手状态](./manage_agent.md#status)、[模型错误](./model_config.md)和[摘要索引](./context.md#empty)。
