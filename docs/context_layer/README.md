# ReMe Context Layer

## 背景

同一份 Harness 对话可以用来接手会话、整理长期偏好和维护项目上下文。`reme start` 默认启动这三条流程。先检查[日志目录和模型服务](./config.md#config)。只需要文件操作和检索时，运行 `reme start config=file_system`。

## 大纲

| 文档 | 主要内容 |
| --- | --- |
| [Overall](./overall.md) | 三条预置流程、[如何通过工作目录关联会话和项目](./overall.md#session-project)、工作区布局和验收 |
| [Harness Watch](./harness_watch.md) | 解析 Codex、Claude Code 对话，保存会话副本并逐轮投递 |
| [Inbox](./inbox.md) | 三种收件箱、分组与领取、确认与恢复 |
| [Agent](./agent.md) | 三条流程的选批示例、任务执行、关闭与重开 |
| [Auto Memory](./context_agent/auto_memory.md) | 从会话输入、技能、工具和 Prompt 到交接文件与接手示例 |
| [Skill](./skill.md) | 写概览、建索引、判断是否提醒 |
| [Tool](./tool.md) | [ReMe Core](./tool.md#reme-core) 的文件和检索工具，[Context Layer](./tool.md#context-layer) 的四个对外工具与 `read_inbox` |
| [Config](./config.md) | [默认项目 Agent 的路径映射](./config.md#projects)、预置流程和保留策略 |
| [Workspace](./workspace.md) | 本地文件系统和 `remefs://` 最终目录对照 |
| [Code](./code.md#code-tree) | `reme/` 变更目录树、[Step 目录与 Job 对照](./code.md#step-layout)、[上下文索引](./code.md#context-index) |

### 可选插件

[Finance Watch](./plugin.md#finance) 只在重大金融事件、重要 AI 事件或 BTC 日涨跌超过 5% 时创建提醒。查看[插件和工作区目录](./plugin.md#finance-layout)。[Auto Daily](./plugin.md#daily) 展示如何组合对话和截图编写工作日记。
