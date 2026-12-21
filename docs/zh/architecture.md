# 设计与架构

ReMe 把记忆放在可以逐条核实的文件里。Agent 能修改结论，人能查看依据。换一个模型、终端或会话，文件路径依旧可以使用，前提是连接同一工作区并拥有相应权限。

![ReMe 架构。左侧采集和整理对话，中间提供 Shell 和 Python，右侧是文件系统与存储后端](../figure/reme-overview-animated.svg)

## 记忆就是文件，文件也能成为记忆

**Memory as File.** 记录一个决定时，把适用条件、依据和下一步写进 Markdown 正文。把简短描述放在 YAML frontmatter 的 `description`，把可复用标签放进 `memory_tags`。以下是 `remefs://project/mailer/retry.md` 的示例内容。

```markdown
---
description: Verify deduplication before changing the retry policy
memory_tags: [mail, retry]
---

The server accepted message 42 before the client timed out.
Replay the same ID and count deliveries.
[Tuesday's observation](tue.md)
```

**File as Memory.** 已有 Markdown 放进可索引目录也能被检索。关键词索引从正文定位段落，标签索引从文件头筛选笔记，链接图从相对链接定位依据。原文更新后索引异步刷新。需要马上核对最新内容时直接读文件。

## 一次调用经过哪里

以 `reme shell cmd="cat remefs://project/mailer/tue.md"` 为例。

1. CLI 把参数交给运行中的服务。HTTP 调用 `/shell`，MCP 工具名为 `reme_shell`。同一个 Job 在不同入口的可见性由服务配置决定。
2. `file_system.yaml` 里的 `shell` 选择 `fs_shell_step`。步骤解析路径，将配置允许的操作和目录与本次请求的范围取交集。
3. 文件系统继续执行访问控制，Storage 负责实际读写。Rust 引擎处理允许读取的内容。每次 Shell 调用从工作区根目录重新开始。
4. Agent 收到结果。需要跨文件循环、去重或汇总时，改用 [Python CodeAct](./python.md)，通过预置的 `reme` 对象访问同一工作区。

[文件系统与权限](./file_system.md) · [服务与工具](./integration.md#http-api) · [命令参考](./reference/jobs.md)

## 从会话记录到上下文查询

![通过会话采集自动写入概览，或让 Agent 直接写入笔记，两条路径共享工作区](../figure/reme5/layers.svg)

| 对象 | 来自哪里 | 如何验证 |
| --- | --- | --- |
| 原始日志 | Codex 或 Claude Code 的本地目录 | 核对授权路径和采集起点 |
| 采集记录 | Watcher 把处理后的消息写到 `resource/` | 使用来源引用中的记录版本和行号 |
| 记忆概览 | Context Agent 读取收件箱引用，维护 `OVERVIEW.md` | 用 `list_context` 找到 `origin_path`，再打开它 |
| 普通笔记 | 人或 Agent 写下的 Markdown | 直接读路径，或用 `search` 找关键词 |
| 索引 | 根据可读文件生成 | 搜索结果与原文不一致时检查刷新和权限 |

一次已完成的对话轮次可以进入多个独立的收件箱。`auto_memory` 整理单次会话，`auto-project` 依据工作目录归属维护项目结论，`auto-dream` 评估长期偏好。每个 Agent 有独立任务和确认进度。[三个范围](./memory.md)之间不会依次自动晋升。

## 哪些内容要保留

- 备份时保留整个工作区以及独立存储后端的数据。索引能重建，手写笔记、已采集的消息、任务覆盖和未读状态需要保存。
- 行号对应特定版本。回看证据时，核实来源仍可读、版本仍匹配。内容变化时重新取证，更新结论。
- [提醒](./reminder.md)是一次需要处理的事件。个人助手读取收件箱后决定如何通知用户。已读、送达和用户确认是不同状态。

接下来可以[用 Shell 和 Python 操作笔记](./quick_start.md)，或[配置跨会话共享](./context.md)。
