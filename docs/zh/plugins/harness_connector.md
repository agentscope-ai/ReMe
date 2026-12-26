# 接入新 Harness

Harness 是承载对话的工具，如 Codex 和 Claude Code。这里用四条模拟消息接入一个新来源，验证重启后每条只采集一次，无需模型。

准备好[开发环境](../developers.md#next)，在仓库外运行以下命令。后续都在 `mail-sample/` 下操作。

```bash
mkdir -p mail-sample/mail_plugin mail-sample/sessions
cd mail-sample
touch mail_plugin/__init__.py
```

按来源选择基类。每个文件一个会话时，继承 [BaseJsonlWatcher](../../../reme/components/connector/harness/base_jsonl.py)，设置 `pattern` 并实现 `parse`。消息存储在 SQLite 时，继承 [BaseSQLiteWatcher](../../../reme/components/connector/harness/base_sqlite.py)，参考 [Hermes](../../../reme/components/connector/harness/hermes.py) 定义会话查询、记录查询、会话编号和解码方法。两者通过 [BaseHarnessWatcher](../../../reme/components/connector/harness/base.py) 绑定存储和收件箱。各来源的 [Journal](../../../reme/components/connector/harness/journal.py) 维护自己的游标并投递引用，共用的 [HarnessStore](../../../reme/components/connector/harness/store.py) 按会话保存消息和图片。

## 先约定一小段输入

本例假设每个文件只含一个会话，每轮各有一条提问和最终回复。保存为 `sessions/mail.jsonl`，保留末尾换行。

```jsonl
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

首行 `sessionId` 决定会话编号 `s1`。[采集器](../../../reme/components/connector/harness/journal.py)要求 `state["session_id"]` 与它一致。来源若没有这个字段，采集器会回退到文件名 `mail`，示例解析器也要相应调整。

## 哪些记录要留下？ {#parse}

| 日志字段 | 用来回答什么问题 | 本例 |
| --- | --- | --- |
| `sessionId` | 属于哪次会话？ | `s1` |
| `turn` | 回答的是哪个问题？ | `t1` |
| `id` | 具体是哪一条消息？ | `m1` / `m2` |
| `cwd` | 当时在哪个项目目录？ | `/work/mailer` |

在 `mail_plugin/watcher.py` 实现 [`parse`](../../../reme/components/connector/harness/base.py)。先保存用户消息的轮次编号，再匹配同一轮的最终回复。

```python
from reme.components.connector import BaseJsonlWatcher
from reme.components.connector.harness.base import content, message

class MailWatcher(BaseJsonlWatcher):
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

真实日志中，`assistant` 还可能表示进度或工具调用。按来源的结束标记识别最终回复。参考 [Codex](../../../reme/components/connector/harness/codex.py) 的事件处理和 [Claude Code](../../../reme/components/connector/harness/claude_code.py) 的交错轮次处理。

## 采集任务怎么找到日志？ {#watch}

保存为 `mail_plugin/plugin.yaml`。`watch_mail` 通过[采集步骤](../../../reme/steps/connector/collection.py)选中 `mail_source`，它用 `mail_log` 解析日志。`start_at: beginning` 让新工作区读取已有样例，`agent_names` 指定收件箱。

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
        - {backend: collect_connector_step, connector: mail_source}
```

将入口和打包规则写入 `pyproject.toml`。

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-plugin"
version = "0.1"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-plugin = "mail_plugin"

[tool.setuptools]
packages = ["mail_plugin"]

[tool.setuptools.package-data]
mail_plugin = ["plugin.yaml"]
```

## 离线跑两次 {#verify}

把以下内容保存为 `mail.yaml`。将 `mail_log` 加入共享存储的来源列表，采集和清理才会覆盖新目录。配置会替换整个列表，所以要保留原有来源。

```yaml
extends: default
plugins: [mail-plugin]
jobs:
  watch_mail: {expose: true}
components:
  resource_store:
    harness:
      sources: [codex, claude_code, openclaw, hermes, mail_log]
```

定时 Job 默认仅供内部调用。这里用 `expose: true` 允许本地 CLI 执行 `watch_mail`。`job=watch_mail` 只执行一次采集，不启动其他定时任务，也不会调用模型。先设置样例路径，再校验和安装。

```bash
export MAIL_SAMPLE_ROOT="$PWD"
reme plugins validate .
pip install -e .
reme plugins list --config mail.yaml
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
```

在全新工作区中，第一轮应返回 `files=1`、`failed_files=0`，第二轮应返回 `files=0`、`failed_files=0`。检查 `workspace/resource/mail_log/s1/messages.jsonl`，应只有 `m1` 和 `m2` 两条消息。旁边的 `cursor.json` 记录进度。若两轮均为零，检查根目录、文件匹配规则及行尾换行。

## 追加一轮，看看重启后从哪里接着读 {#resume}

每次 `reme start … job=watch_mail` 都是新进程。仍在同一个终端和工作区，追加第二轮并验证。

```bash
cat >> sessions/mail.jsonl <<'JSONL'
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m3","role":"user","text":"Retry now?","time":"2026-01-02T09:01:00Z"}
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m4","role":"assistant","text":"Check delivery first","time":"2026-01-02T09:01:02Z"}
JSONL
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
python - <<'PY'
import json
with open("workspace/resource/mail_log/s1/messages.jsonl") as f:
    ids = [json.loads(line)["message_id"] for line in f]
assert ids == ["m1", "m2", "m3", "m4"], ids
print(ids)
PY
```

再次返回 `files=1`，四个编号应各出现一次。`cursor.json` 记录进度。这里仅执行采集，不会生成摘要。

## 接真实日志前还要检查什么？

1. 首轮检查 `resource/mail_log/` 和 auto_memory 的待处理批次，确认工作目录与消息身份。追加第二轮、重启、再次轮询，旧轮次不能重复。
2. 模拟写入失败和原日志截断，核对游标恢复、脱敏和长度限制。同一组采集器和收件箱应使用同一个文件系统。
3. 继续验证 Agent 对新来源的授权读取、上下文查询和清理。要支持外部引用，在 [Shell 配置](../../../reme/builtin/config/file_system.yaml) 的 `session_sources` 中加入 `mail_log`。验证原文过期后旧引用无法再读取内容。

如果日志里只有投递状态，没有用户和助手的一问一答，直接按[业务事件](./domain_context_agent.md)处理。准备把采集器交给同事时，先[检查安装包](./testing.md#wheel)，再用安装后的版本重跑上面的两轮日志。
