# 接收新会话

先按[配置说明](./configuration.md)将日志输入切换到允许处理的目录。只要运行文件工具，就不需要采集日志。

| Connector | 环境变量 | 日志匹配方式 |
| --- | --- | --- |
| Codex | REME_CODEX_SESSIONS | `*/*/*/rollout-*.jsonl` |
| Claude Code | REME_CLAUDE_PROJECTS | `*/*.jsonl` |

![日志采集、收件箱和完成确认](../figure/reme5/pipeline.svg)

## 采集的消息保存在哪里？

Harness Watcher 解析新增事件，对消息做脱敏和长度限制，再写入 `remefs://resource/codex/<session_id>.jsonl` 或 `remefs://resource/claude_code/<session_id>.jsonl`。支持的图片附件保存在 `resource/images/`。原始日志仍留在各自的 Harness 目录中。

一轮对话完成后，Watcher 将这轮对话的引用放入各个已配置的收件箱。[Context Agent](./context_agent.md) 根据会话标识、版本和行号范围读取对应片段，更新[共享记忆](./memory.md)。这里的行号对应 ReMe 采集后保存的 JSONL 文件。

## 第一轮为什么可能为空？

默认从日志末尾开始。启动后，在已授权目录生成一轮新的完整对话，等待轮询，再看 `reme manage_agent action=list`。要从头读取一份脱敏样例，可以在继承 `default` 的 YAML 中设置以下内容，并选择新工作区。

```yaml
extends: default
components:
  connector:
    local_codex:
      start_at: beginning
```

每个来源保存增量读取位置。消息经过解析、脱敏和长度限制后进入资源记录，待处理批次交给 Inbox。读取进度和批次确认是两件事，模型执行失败时需要保留未处理数据。脱敏不能代替对输入范围的审核。

## 另一种采集示例

`connector.yaml` 继承 `file_system`，其中的截屏任务默认关闭。只有在获得明确许可并确认屏幕内容可以保存时才考虑启用。要接入自己的会话格式，见 [Harness Connector](./plugins/harness_connector.md)。
