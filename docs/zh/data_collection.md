# 数据采集

用户在 Codex 里说「服务端已经接收了 42 号邮件，先保留一次重试」。ReMe 怎样知道这轮讨论结束了？如果服务中途重启，又怎样避免把上周的对话当成新消息？

ReMe 要记住两件事。**上次读到哪儿了？** 它记下在客户端日志里已经读了多少字节，下次从这里继续。**这句话存在哪儿？** 它还记下这句话在工作区副本里的行号，让不同的助手都能找到原文。

![采集器记住日志读到哪里，每个 Agent 分别记录自己处理到了哪里](../figure/reme5/pipeline.svg)

## 从哪一行开始读

[默认情况下](../../reme/builtin/config/default.yaml)，ReMe 启动时检查一次 Codex 和 Claude Code 的日志，之后每分钟再看一次。

第一次打开已有日志时，ReMe 从文件末尾开始（`start_at=end`），所以昨天的对话不会一下子全被读进来。以后重启，只要上次记下的位置（游标）还有效，就从那里接着读。

[Watcher](../../reme/components/connector/harness/base.py) 把配置的本机目录交给 Rust。[目录扫描器](../../rust/src/watcher/scanner.rs)发现文件变化，[JSONL 读取器](../../rust/src/watcher/jsonl.rs)按完整记录返回数据。客户端刚写完半行时，等待后续内容补齐，避免把不完整 JSON 当成消息。

这里的读取对象是授权的本机日志目录。切换 ReMe 的存储后端不会改变客户端写日志的位置。启用前请确认目录范围和模型的数据使用要求，详见[会话采集](./connector.md)。

## 一行日志不等于一轮对话

原始日志可能包含用户输入、中间进度、工具事件和最终回复。两个 Connector 各自解释客户端事件，再交给共同的[采集逻辑](../../reme/components/connector/harness/journal.py)。

| 来源 | 怎样识别结束 | 如何避免过早投递 |
| --- | --- | --- |
| [Codex](../../reme/components/connector/harness/codex.py) | 识别最终回复及任务完成事件 | 异步送达的提问即使标为 `final_answer`，也按中间消息处理 |
| [Claude Code](../../reme/components/connector/harness/claude_code.py) | 助手的结束原因为 `end_turn` 时产生最终回复 | 其他中间回复保留为进度 |

只有出现最终回复，采集器才向收件箱投递完整轮次的引用。因此，看到原始日志增长并不意味着这一轮已经可以整理。

## 工作区里保存了什么

以会话 `codex/s42` 为例，默认工作区里有三种记录。

| 相对路径 | 用途 |
| --- | --- |
| `resource/codex/s42.jsonl` | 规范化后的消息，每行一条 |
| `resource/codex/s42.session.json` | 记录来自哪里、是哪一版，用来核对引用是否仍然有效 |
| `resource/codex/s42.cursor.json` | 已提交的来源读取位置，供下次轮询恢复 |

文本经过[脱敏](../../reme/components/connector/harness/redaction.py)和长度限制。默认每条消息保留最多 1,000 个文本字符，超长时保留首尾并记录省略量。支持的图片单独存放在 `resource/images/`。核对关键数字时，如果消息中间被省略，应回到获准访问的原始日志确认。

举个例子，`ranges=[[8,10]]` 表示去工作区的副本读第 8 到第 10 行。一轮对话也可以分散在好几段里。

如果这份文件被换掉了，新文件的第 8 行可能已经是另一句话。所以 [ReMe](../../reme/components/connector/harness/sessions.py) 还会记下这份记录的版本标识 `generation`，一起核对。

## 中断后从哪里继续

采集器先把消息和相关信息存好，再把原文位置发给收件箱，最后记下[这次读到了哪里](../../rust/src/watcher/cursor.rs)。到这里就能继续读下一轮，不用等模型写完摘要。

如果消息刚发出去，ReMe 就在保存进度前停了，下次可能再读一遍。收件箱会认出哪些对话已经在排队，哪些已经处理完了。

[清理任务](../../reme/steps/connector/cleanup_resource.py)默认每天检查过期副本，图片和会话的保留参数分别为 7 天和 90 天。清理会检查待处理会话等保护条件。已生成的记忆独立保存，摘要仍在并不保证所有历史引用都能打开。

下一步看[消息与调度](./inbox_scheduling.md)，了解同一轮对话为什么会在不同时间进入会话记忆和项目记忆。
