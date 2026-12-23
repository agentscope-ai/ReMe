# 设计与架构

客户端提示“发送超时”，你会再点一次发送吗？如果服务端已经收到了第一封邮件，再发一次，收件人可能就会收到两封。

要回答这个问题，得先查清楚发生了什么，再判断上次的处理办法这次还能不能用。ReMe 把这两件事分开做。

- **记忆基础设施**让你和助手把记录存成文件，随时查原文、找出处、做统计。

- **上下文层**帮助手把新记录和旧结论放在一起比较。比如，周二测试通过了，周三重启服务后却出了问题，原来的结论就得补上适用条件。

![直接使用文件工具，或从授权会话整理概览，两种方式共享同一工作区](../figure/reme-overview-animated.svg)

## 看懂一条记录的三个位置 {#locations}

假设你问“现在能把重试改成三次吗？”下面三处都可能提到重试，但能回答的问题不同。

| 想核对什么 | 在哪里找 | 例子 |
| --- | --- | --- |
| 当时怎么说的 | [采集到的会话](./data_collection.md)，例如 `resource/codex/` 里的记录 | “考虑增加到三次，先别改代码。” |
| 测试发现了什么 | [主题笔记](./memory_files.md)，例如 `project/mailer/retry.md` | 同一进程里可以去重，重启后仍会重复投递。 |
| 团队现在怎么做 | [项目摘要](./context.md#list-context)，例如 `project/mailer/SUMMARY.md` | 暂时只重试一次。先解决重启后的重复投递。 |

知道结论后，可以沿着笔记里的引用回去核对。只手写了项目笔记时，也能直接从笔记开始，不必先有聊天记录。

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

**File as Memory**。已有的 Markdown 放进索引覆盖的目录也能参与检索。知道路径时，可以直接读取原文。只记得线索时，按问题选择入口。

| 想知道什么 | 查询入口 | 依据 |
| --- | --- | --- |
| 哪篇笔记提到 `accepted`？ | `search` | [全文索引](./indexes/full_text.md)定位正文片段 |
| 哪些笔记都与重试有关？ | `list_tags`、`search` | [标签索引](./indexes/tags.md)读取 `memory_tags` |
| 哪些笔记引用了周二的记录？ | `traverse` | [链接图索引](./indexes/links.md)从 `tue.md` 反查入链 |
| 目前项目允许重试几次？ | `list_context` | [上下文索引](./indexes/context.md)返回项目 `SUMMARY.md` 的正文 |

最后一行需要有人或 Agent 写下摘要。只保存上面的 `retry.md`，前三种查询就有了线索，项目摘要仍可能为空。

## 一次调用经过哪里

[快速开始](./quick_start.md#notes)写入周一和周二的笔记后，用一条命令找出一项待办。

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

1. **入口**。[CLI](../../reme/services/cli/remote.py) 向已启动的 HTTP 服务请求 `/shell`。使用 MCP 服务时，客户端可以把同一段 `cmd` 传给 `reme_shell`。入口只提供配置允许的 [Job](./runtime.md)。
2. **选任务（Job）。** ReMe 在[配置文件](../../reme/builtin/config/file_system.yaml)里找到 `shell` 这项[任务](../../reme/jobs/base.py)。配置里写着，执行这项任务要用 `fs_shell_step`。
3. **查权限（Step）。** [Shell 步骤](../../reme/steps/file_system/execution.py)先看服务允许做什么，再看你这次有权做什么。两边都允许，才能操作。它通过 [Ref](../../reme/steps/file_system/_base.py) 指明需要文件系统，[ReMe](../../reme/core/dependencies.py) 根据配置找到默认的 `components.file_system.default`。
4. **组件**。[记忆文件系统](./memory_fs.md)核对实际路径，交给存储后端读取。[Linux-style Shell](./shell_engine.md) 在授权范围内匹配文本，拿到第一条结果就可以停止后续扫描。需要合并重复待办时，[Python CodeAct](./python_engine.md) 可以读取同一批文件。

## 从会话记录到上下文查询

`file_system` 预设已经支持文件操作和四类索引，无需配置模型就能查询手写的摘要。[默认预设](../../reme/builtin/config/default.yaml)继承它，增加会话采集、收件箱和 Context Agent。配置模型并授权会话目录后，就可以[体验自动整理](./quick_start_context.md)。

### 一轮对话怎样变成可查询的项目决定？ {#flow}

<div class="reme-flow">

1. **采集会话** 保存重复投递的原话
2. **发到收件箱** 把原文位置发给助手
3. **核对旧结论** 发现重启后去重失效
4. **更新笔记** 记下依据和重试次数
5. **刷新索引** 查询时读到新摘要

</div>

想直接查原话，可以从采集记录读起。想知道团队最终怎么做，就查项目摘要。只用文件服务时，你也可以自己从第 4 步开始，手写笔记和摘要。

假设周二验证了同一进程内重试可以去重，周三却发现服务重启后重复投递。新证据如何改变项目结论？

1. [数据采集](./data_collection.md)把获准读取的对话存到 `resource/` 里，记下这段话在哪个版本的第几行，方便以后查原文。
2. [消息与调度](./inbox_scheduling.md)把这轮对话的原文位置发给三个内置 Agent。每个 Agent 自己决定何时处理、一次处理多少，并记下自己处理到了哪里。
3. [记忆范围](./memory.md)决定结论写在哪里。`auto_memory` 记录本次测试进度。工作目录绑定到 `mailer` 后，`auto-project` 可以更新项目决定。`auto-dream` 可以判断这次测试没有体现跨项目偏好，保留全局记忆原样。插件还可以按自己的任务维护领域记忆。
4. [Context Agent](./context_agent.md) 读完本批必需材料，对照旧记录，按需更新主题和摘要。例如，把「重试可以去重」修订为「同一进程内已验证，重启后仍会重复投递，先保留一次重试」。
5. [索引刷新](./indexes/overview.md)后，运行下面的查询就能看到已写入的项目摘要。需要用户采取行动时，具备相应权限的 Agent 还可以单独提交[提醒](./proactive.md)。

```bash
reme list_context type=project project_name=mailer
```

## 查询结果不符合预期时怎么排查

| 现象 | 先检查什么 |
| --- | --- |
| 刚写入的笔记搜不到 | 先[对照原文和搜索结果](./troubleshooting.md#search-check)，再看[索引是否就绪](./memory_search.md#refresh) |
| 能搜到笔记，项目摘要却为空 | 读 `remefs://project/mailer/SUMMARY.md`。若期待自动更新，按[项目检查步骤](./project_memory.md#verify)核对工作目录和整理进度 |
| 摘要还在，引用却无法打开 | 按[原文引用](./context.md#evidence)核对文件版本、行号和读取权限 |

## 哪些内容要保留

[备份](./backup.md#scope)时，除了笔记，还要保存采集到的对话、自定义任务和收件箱里的处理进度。用独立数据库或远程存储时，记得把那里的数据也备份好。

只要原文还在，就能重建索引和[快照](../../reme/components/index/snapshot.py)。反过来，只有索引，找不回删掉的原文。
