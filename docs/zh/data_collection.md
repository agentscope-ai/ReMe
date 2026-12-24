# 数据采集

采集器记录两个位置。**客户端日志的字节偏移**决定下次从哪里继续，**工作区副本的行号**让助手回到原话。

![采集器记住日志读到哪里，每个 Agent 分别记录自己处理到了哪里](../figure/reme5/pipeline.svg)

## 从哪一行开始读

[默认预设](../../reme/builtin/config/default.yaml)在启动时和之后每分钟检查获准读取的日志。首次扫描从已有文件末尾开始（`start_at=end`），重启后优先沿用有效游标。需要导入历史时，见[采集会话](./connector.md#history)。

[Watcher](../../reme/components/connector/harness/base.py) 把配置的本机目录交给 Rust。[目录扫描器](../../rust/src/watcher/scanner.rs)发现文件变化，[JSONL 读取器](../../rust/src/watcher/jsonl.rs)按完整记录返回数据。客户端刚写完半行时，等待后续内容补齐，避免把不完整 JSON 当成消息。

## 一行日志不等于一轮对话

原始日志可能包含用户输入、中间进度、工具事件和最终回复。两个 Connector 各自解释客户端事件，再交给共同的[采集逻辑](../../reme/components/connector/harness/journal.py)。

| 来源 | 怎样识别结束 | 如何避免过早投递 |
| --- | --- | --- |
| [Codex](../../reme/components/connector/harness/codex.py) | 识别最终回复及任务完成事件 | 异步送达的提问即使标为 `final_answer`，也按中间消息处理 |
| [Claude Code](../../reme/components/connector/harness/claude_code.py) | 助手的结束原因为 `end_turn` 时产生最终回复 | 其他中间回复保留为进度 |

只有出现最终回复，采集器才向收件箱投递完整轮次的引用。因此，看到原始日志增长并不意味着这一轮已经可以整理。

## 工作区里保存了什么

| 相对路径 | 用途 |
| --- | --- |
| `resource/codex/s42.jsonl` | 规范化后的消息，每行一条 |
| `resource/codex/s42.session.json` | 记录来自哪里、是哪一版，用来核对引用是否仍然有效 |
| `resource/codex/s42.cursor.json` | 已提交的来源读取位置，供下次轮询恢复 |

`ranges=[[8,10]]` 指副本的第 8 至 10 行，一轮对话可以有多段范围。文件被替换后，相同行号可能指向不同的话，所以[引用](../../reme/schema/context.py)还包含 `generation` 用来核对版本。

副本经过脱敏和长度限制。遇到省略标记，回到获准访问的原始日志核对关键数字。图片单独保存在 `resource/images/`。

## 中断后从哪里继续

[采集器](../../reme/components/connector/harness/journal.py)依次保存消息、投递引用、提交游标，无需等待模型。如果投递后还没保存游标就重启，收件箱会识别重放的引用，避免重复排队。

副本过期后，已生成的记忆仍会保留，原文引用却可能打不开。见[清理任务](../../reme/steps/connector/cleanup_resource.py)和[保留期限](./connector.md#retention)。

下一步看[消息与调度](./inbox_scheduling.md)，了解同一轮对话为什么会在不同时间进入会话记忆和项目记忆。
