# 数据采集

采集器记录两个位置。**来源游标**记下客户端日志的字节偏移或数据库里每个会话的记录序号。**工作区副本的行号**让助手回到原话。

![采集器记住日志读到哪里，每个 Agent 分别记录自己处理到了哪里](../figure/reme5/pipeline.svg)

## 从哪一行开始读

[默认预设](../../reme/builtin/config/default.yaml)在启动时和之后每分钟检查获准读取的日志。首次扫描从已有文件末尾开始（`start_at=end`），重启后优先沿用有效游标。需要导入历史时，见[采集会话](./connector.md#history)。

[JSONL 采集器](../../reme/components/connector/harness/base_jsonl.py) 把配置的本机目录交给 Rust。[目录扫描器](../../rust/src/watcher/scanner.rs)发现文件变化，[JSONL 读取器](../../rust/src/watcher/jsonl.rs)按完整记录返回数据。客户端刚写完半行时，等待后续内容补齐，避免把不完整 JSON 当成消息。

[SQLite 采集器](../../reme/components/connector/harness/base_sqlite.py)按会话读取已提交的记录。OpenClaw 使用 `transcript_events.seq`，Hermes 使用 `messages.id`。首次从末尾开始时，采集器记下已有会话的边界。如果用户已经提问、助手稍后才回答，采集器会把提问和回答一起交给收件箱。

## 一行日志不等于一轮对话

原始日志可能包含用户输入、中间进度、工具事件和最终回复。各个 Connector 分别解释客户端事件，再交给共同的[采集逻辑](../../reme/components/connector/harness/journal.py)。

| 来源 | 怎样识别结束 | 如何避免过早投递 |
| --- | --- | --- |
| [Codex](../../reme/components/connector/harness/codex.py) | 识别最终回复及任务完成事件 | 异步送达的提问即使标为 `final_answer`，也按中间消息处理 |
| [Claude Code](../../reme/components/connector/harness/claude_code.py) | 助手的结束原因为 `end_turn` 时产生最终回复 | 其他中间回复保留为进度 |
| [OpenClaw](../../reme/components/connector/harness/openclaw.py) | 助手的 `stopReason` 为 `stop` 且没有工具调用 | 跳过旁支和内部输入，工具调用中的文字只记为进度 |
| [Hermes](../../reme/components/connector/harness/hermes.py) | 助手正常结束或未标注结束原因，且没有工具调用 | 排除隐藏消息、模型专用消息、子 Agent 和定时任务 |

用户先发一张图，助手说“正在检查”并调用工具，用户又补充一句“只看右边”。等最终回复出现，收件箱才会收到这一轮的引用，包含最初的图片、中间进度、用户补充和最终回复。工具结果和隐藏推理不会写入副本。

## 工作区里保存了什么

| 相对路径 | 用途 |
| --- | --- |
| `resource/codex/s42.jsonl` | 规范化后的消息，每行一条 |
| `resource/codex/s42.session.json` | 记录来自哪里、是哪一版，用来核对引用是否仍然有效 |
| `resource/codex/s42.cursor.json` | 已提交的来源读取位置，供下次轮询恢复 |

`ranges=[[8,10]]` 指副本的第 8 至 10 行，一轮对话可以有多段范围。文件被替换后，相同行号可能指向不同的话，所以[引用](../../reme/schema/context.py)还包含 `generation` 用来核对版本。

副本经过脱敏和长度限制。遇到省略标记，回到获准访问的原始日志核对关键数字。文字和图片按原顺序保留。通过校验的内嵌图片单独保存在 `resource/images/`，重复图片共用一份。外部图片链接、本机图片路径、音频、视频和文档只保留 `missing: true` 占位。采集器不会打开这些链接或路径。如果 Hermes 写入数据库时已把图片转成 `[screenshot]`，ReMe 只能保留这个标记。

## 中断后从哪里继续

[采集器](../../reme/components/connector/harness/journal.py)依次保存消息、投递引用、提交游标，无需等待模型。如果投递后还没保存游标就重启，收件箱会识别重放的引用，避免重复排队。

副本过期后，已生成的记忆仍会保留，原文引用却可能打不开。见[清理任务](../../reme/steps/connector/cleanup_resource.py)和[保留期限](./connector.md#retention)。

下一步看[消息与调度](./inbox_scheduling.md)，了解同一轮对话为什么会在不同时间进入会话记忆和项目记忆。
