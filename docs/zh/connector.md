# 接收新会话

先按[配置说明](./configuration.md)将日志输入切换到允许处理的目录。只要运行文件工具，就不需要采集日志。

| Connector | 环境变量 | 日志匹配方式 |
| --- | --- | --- |
| Codex | REME_CODEX_SESSIONS | `*/*/*/rollout-*.jsonl` |
| Claude Code | REME_CLAUDE_PROJECTS | `*/*.jsonl` |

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
