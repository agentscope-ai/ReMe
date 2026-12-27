# 设计与架构

邮件发送超时，能再发一次吗？如果服务端已收到邮件，重发可能让收件人收到两封。

ReMe 的**文件系统（File System）**负责保存文件和建立索引，方便核对当时发生了什么。**上下文层（Context Layer）**采集新证据，由助手据此更新同一工作区里的决定和摘要。

![直接使用文件工具，或从授权会话整理概览，两种方式共享同一工作区](../figure/reme-overview-animated.svg)

## 两层分别由哪些插件提供？ {#layers}

ReMe 内置八个插件。文件系统可以独立使用，上下文层通过 `context` 依赖文件系统。[配置](./configuration.md)中的 `plugins` 填下表的插件名，框架会自动加载依赖，共用的依赖只加载一次。

| 所属层 | 内置插件 | 用途 | 直接依赖 |
| --- | --- | --- | --- |
| File System | `file-system` | 读写文件、建立索引、搜索笔记和查询已有摘要 | 无 |
| Context Layer | `context` | 提供消息收件箱、采集和清理步骤 | `file-system` |
| Context Layer | `context-agent` | 运行和管理助手，提供模型、工具和提醒 | `context` |
| Context Layer | `connector-harness` | 采集本地会话，默认读取 Codex 和 Claude Code | `context` |
| Context Layer | `connector-screenshot` | 采集屏幕截图，采集任务默认关闭 | `context` |
| Context Layer | `auto-memory` | 为下次会话整理交接笔记 | `context-agent`、`connector-harness` |
| Context Layer | `auto-dream` | 从多次会话中提炼稳定的全局偏好 | `context-agent`、`connector-harness` |
| Context Layer | `auto-project` | 按绑定的项目目录更新项目记忆 | `context-agent`、`connector-harness` |

例如，选择 `auto-project` 会连带启用本地会话采集。独立安装的 `auto-finance` 也在上下文层工作，只直接依赖 `context-agent`，从自己的金融数据源获取消息。单独选它时不会采集本地会话或屏幕截图。

## 看懂一条记录的三个位置 {#locations}

假设你问“现在能把重试改成三次吗？”下面三处都可能提到重试，但能回答的问题不同。

| 想核对什么 | 在哪里找 | 例子 |
| --- | --- | --- |
| 当时怎么说的 | [采集到的会话](./data_collection.md)，例如 `resource/codex/` 里的记录 | “考虑增加到三次，先别改代码。” |
| 测试发现了什么 | [主题笔记](./memory_files.md)，例如 `project/mailer/retry.md` | 同一进程里可以去重，重启后仍会重复投递。 |
| 团队现在怎么做 | [项目摘要](./context.md#list-context)，例如 `project/mailer/SUMMARY.md` | 暂时只重试一次。先解决重启后的重复投递。 |

## 记忆就是文件，文件也能成为记忆

**Memory as File**。把决定、依据和下一步写进 Markdown，给它一个稳定的工作区路径。下面是一份 `remefs://project/mailer/retry.md` 主题笔记。

```markdown
---
description: Verify deduplication before changing the retry policy
memory_tags: [mail, retry]
---

The server accepted message 42 before the client timed out.
Replay the same ID and count deliveries.
[Tuesday's observation](tue.md)
```

**File as Memory**。已有 Markdown 放进[索引覆盖的目录](./indexes/overview.md)也能检索。比如用[全文索引](./indexes/full_text.md)查 `accepted`，按[标签](./indexes/tags.md) `retry` 缩小范围，或从 `tue.md` 反查[引用它的笔记](./indexes/links.md)。

[`list_context`](./indexes/context.md) 读取单独写入的 `SUMMARY.md`。只有 `retry.md` 时，能查到笔记，项目摘要仍可能为空。

## 一次调用经过哪里

[快速开始](./quick_start.md#notes)写入周一和周二的笔记后，用一条命令找出一项待办。

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

1. **入口。** [CLI](../../reme/app/services/cli/commands.py) 请求 HTTP 服务的 `/jobs/shell`。MCP 客户端把同一段 `cmd` 传给 `shell`。两者都受[服务授权](./runtime.md)约束。
2. **Job。** [文件预设](../../reme/plugins/file_system/plugin.yaml)指定 `shell` 这个 [Job](../../reme/app/jobs/base.py) 执行 `fs_shell_step`。
3. **Step。** [Shell 步骤](../../reme/plugins/file_system/steps/execution.py)取配置权限与调用方权限的交集。[依赖解析](../../reme/app/core/dependencies.py)把步骤声明的 [`Ref`](../../reme/plugins/file_system/steps/base.py) 绑定到 `components.file_system.file-system.default`。
4. **组件。** [文件系统](./memory_fs.md)核对路径，通过存储后端读文件。[Shell](./shell_engine.md) 找到第一条待办即可停止扫描。[Python](./python_engine.md) 也能处理同一批文件。

## 从会话记录到上下文查询

`file_system` 预设已经支持文件操作和四类索引，无需配置模型就能查询手写的摘要。[默认预设](../../reme/builtin/config/default.yaml)还会启用会话采集、收件箱和 Context Agent。配置模型并授权会话目录后，就可以[体验自动整理](./quick_start_context.md)。

### 一轮对话怎样变成可查询的项目决定？ {#flow}

周二的测试表明，同一进程内重试能去重。周三重启服务后，邮件却发了两次。

<div class="reme-flow">

1. **[采集会话](./data_collection.md)** 保存原话和行号
2. **[分发消息](./inbox_scheduling.md)** 传递原文位置
3. **[核对证据](./context_agent.md)** 发现重启后去重失效
4. **[更新记忆](./memory.md)** 补充重试条件
5. **[刷新索引](./indexes/overview.md)** 查到新摘要

</div>

`auto_memory` 记录会话进度。把工作目录[绑定到 `mailer`](./project_memory.md#bind) 后，`auto-project` 可以把决定修订为「重启后仍会重复投递，暂时只重试一次」。`auto-dream` 负责跨项目记忆，有必要时可以[发出提醒](./proactive.md)。三个助手各自记录进度。

```bash
reme list_context type=project project_name=mailer
```

## 查询结果不符合预期时怎么排查

| 现象 | 先检查什么 |
| --- | --- |
| 刚写入的笔记搜不到 | 先[对照原文和搜索结果](./troubleshooting.md#search-check)，再看[索引是否就绪](./memory_search.md#refresh) |
| 能搜到笔记，项目摘要却为空 | 读 `remefs://project/mailer/SUMMARY.md`。若期待自动更新，按[项目检查步骤](./project_memory.md#verify)核对工作目录和整理进度 |
| 摘要还在，引用却无法打开 | 按[原文引用](./context.md#evidence)核对文件会话代次、行号和读取权限 |

## 哪些内容可以重建

只要原文还在，就能重建索引和[快照](../../reme/plugins/file_system/components/index/snapshot.py)。反过来，只有索引，找不回删掉的原文。
