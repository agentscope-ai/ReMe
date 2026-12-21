# 贡献 Harness Connector

Harness 是承载 Agent 会话的工具，例如 Codex 和 Claude Code。让 ReMe 读取另一种日志时，先把来源事件转换成统一消息。可参考 [Codex](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/codex.py) 对重复事件的处理和 [Claude Code](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/claude_code.py) 对交错轮次的关联。

先在 ReMe 仓库根目录用独立的 Python 3.11+ 环境运行 `python -m pip install -e ".[core]"`。再到仓库外创建一个示例工程，后续命令都在 `mail-sample/` 下运行。

```bash
mkdir -p mail-sample/mail_plugin mail-sample/sessions
cd mail-sample
touch mail_plugin/__init__.py
```

## 先约定一小段输入

假设每个 JSONL 文件只记录一个会话，轮次顺序执行，一条用户消息对应一条最终回复。把以下合成数据保存到示例根目录下的 `sessions/mail.jsonl`。

```jsonl
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

首行的 `sessionId` 决定会话身份，所以 `mail.jsonl` 可以存放会话 `s1`。普通 JSONL 如果没有这个字段，ReMe 会使用去掉扩展名的文件名。解析器写回的 `state["session_id"]` 必须与这一身份一致，否则该文件会计入 `failed_files`。保存时保留末尾换行。

## 实现解析器

在 `mail_plugin/watcher.py` 中实现下面的类。`content` 处理文本，`message` 生成带身份和工作目录的消息。真实来源若有分段回复和工具事件，要先按来源协议关联，不能把每个片段都当作最终回复。

```python
from reme.components.connector import BaseHarnessAgentWatcher
from reme.components.connector.harness.base import content, message

class MailWatcher(BaseHarnessAgentWatcher):
    pattern = "sessions/*.jsonl"

    def parse(self, record, state):
        if record["role"] == "user":
            state.update(session_id=record["sessionId"], turn_id=record["turn"],
                         cwd=record["cwd"], sequence=0)
        elif record["role"] != "assistant" or record["turn"] != state.get("turn_id"):
            return None
        return message(state, record["role"], content(record["text"]),
                       record["time"], identity=record["id"],
                       phase="final_answer" if record["role"] == "assistant" else None)
```

## 声明采集任务

将清单保存为 `mail_plugin/plugin.yaml`。稍后用 `MAIL_SAMPLE_ROOT` 指定示例工程的绝对路径。`start_at: beginning` 让新工作区读到现有样例。`agent_names` 选定接收会话的收件箱。

```yaml
backends:
  mail_log: mail_plugin.watcher:MailWatcher
application_defaults:
  components:
    connector:
      mail_source:
        backend: mail_log
        root: ${MAIL_SAMPLE_ROOT}
        start_at: beginning
        agent_names: [auto_memory]
  jobs:
    watch_mail:
      backend: cron
      cron: "* * * * *"
      steps:
        - {backend: harness_watch_step, connector: mail_source}
```

将以下内容保存为 `pyproject.toml`。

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

## 离线跑两次

把以下内容保存为 `mail.yaml`。

```yaml
extends: default
plugins: [mail-plugin]
```

`job=watch_mail` 在本地只执行一次采集，不启动其他定时任务，也不会调用模型。先设置样例路径，再校验和安装。

```bash
export MAIL_SAMPLE_ROOT="$PWD"
reme plugins validate .
python -m pip install -e .
reme plugins list --config mail.yaml
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
```

在全新工作区中，第一轮应返回 `files=1`、`failed_files=0`，第二轮应返回 `files=0`、`failed_files=0`。检查 `workspace/resource/mail_log/s1.jsonl`，应只有 `m1` 和 `m2` 两条消息。旁边的 `s1.cursor.json` 记录进度。若两轮均为零，检查根目录、文件匹配规则及行尾换行。

## 验收边界

1. 首轮检查 `resource/mail_log/` 和 auto_memory 的待处理批次，确认工作目录与消息身份。追加第二轮、重启、再次轮询，旧轮次不能重复。
2. 模拟写入失败和原日志截断，核对游标恢复、脱敏和长度限制。同一组采集器和收件箱应使用同一个文件系统。
3. 继续验证 Agent 对新来源的授权读取、上下文查询和清理。目前 [默认配置](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) 的会话路径与[资源清理代码](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) 显式列出了两个内置来源。以上清单只演示采集，新来源上线前需要补齐这些入口及测试。
