# 贡献 Harness Connector

Harness 是承载 Agent 会话的工具，例如 Codex 和 Claude Code。让 ReMe 读取另一种日志时，先把来源事件转换成统一消息。可参考 [Codex](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/codex.py) 对重复事件的处理和 [Claude Code](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/claude_code.py) 对交错轮次的关联。

## 先约定一小段输入

假设每个 JSONL 文件只记录一个会话，轮次顺序执行，一条用户消息对应一条最终回复。把以下合成数据保存到示例根目录下的 `sessions/s1.jsonl`。

```jsonl
{"session":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"session":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

## 实现解析器

在 `mail_plugin/watcher.py` 中实现下面的类。`content` 处理文本，`message` 生成带身份和工作目录的消息。真实来源若有分段回复和工具事件，要先按来源协议关联，不能把每个片段都当作最终回复。

```python
from reme.components.connector import BaseHarnessAgentWatcher
from reme.components.connector.harness.base import content, message

class MailWatcher(BaseHarnessAgentWatcher):
    pattern = "sessions/*.jsonl"

    def parse(self, record, state):
        if record["role"] == "user":
            state.update(session_id=record["session"], turn_id=record["turn"],
                         cwd=record["cwd"], sequence=0)
        elif record["role"] != "assistant" or record["turn"] != state.get("turn_id"):
            return None
        return message(state, record["role"], content(record["text"]),
                       record["time"], identity=record["id"],
                       phase="final_answer" if record["role"] == "assistant" else None)
```

## 声明采集任务

以下是配合 `default` 的最小采集清单。按[插件包结构](./index.md)注册 `mail_plugin`，把根目录换成样例实际所在的绝对目录。仅在隔离工作区回放样例。

```yaml
backends:
  mail_log: mail_plugin.watcher:MailWatcher
application_defaults:
  components:
    connector:
      mail_source:
        backend: mail_log
        root: /work/mail-sample
        start_at: beginning
        agent_names: [auto_memory]
  jobs:
    watch_mail:
      backend: cron
      cron: "* * * * *"
      steps:
        - {backend: harness_watch_step, connector: mail_source}
```

在项目根目录新建 `pyproject.toml`，将上面的清单保存到 `mail_plugin/plugin.yaml`，并创建空的 `mail_plugin/__init__.py`。

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-plugin"
version = "0.1.0"

[project.entry-points."reme.plugins"]
mail-plugin = "mail_plugin"

[tool.setuptools]
packages = ["mail_plugin"]

[tool.setuptools.package-data]
mail_plugin = ["plugin.yaml"]
```

```bash
reme plugins validate .
python -m pip install -e .
```

在独立的宿主配置中启用插件。先按[配置说明](../configuration.md)隔离两个内置日志目录，再加载这份配置。

```yaml
extends: default
plugins: [mail-plugin]
```

## 验收边界

1. 首轮检查 `resource/mail_log/` 和 auto_memory 的待处理批次，确认工作目录与消息身份。追加第二轮、重启、再次轮询，旧轮次不能重复。
2. 模拟写入失败和原日志截断，核对游标恢复、脱敏和长度限制。同一组采集器和收件箱应使用同一个文件系统。
3. 继续验证 Agent 对新来源的授权读取、上下文查询和清理。目前 [默认配置](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) 的会话路径与[资源清理代码](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) 显式列出了两个内置来源。以上清单只演示采集，新来源上线前需要补齐这些入口及测试。
