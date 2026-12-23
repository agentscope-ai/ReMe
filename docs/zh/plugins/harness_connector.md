# 接入新 Harness

你的编程助手把“查一下 42 号邮件”和“服务器已接收”写进了日志。怎样让 ReMe 知道这是同一轮问答？怎么保证第二次打开日志时，不会再记一遍？这篇用两行日志演示，全程不用模型。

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

首行的 `sessionId` 决定会话身份，所以 `mail.jsonl` 可以存放会话 `s1`。如果日志没有这个字段，ReMe 会用文件名里的 `mail`。那种格式也要改下面的解析器，因为示例直接读取 `record["sessionId"]`。解析器写回的 `state["session_id"]` 必须与这一身份一致，否则该文件会计入 `failed_files`。保存时保留末尾换行。

## 哪些记录要留下？ {#parse}

把 [parse](../../../reme/components/connector/harness/base.py) 当成逐行翻译。读到用户的问题，先记下这轮的编号。读到助手的回复，核对编号再把它和问题放在一起。

| 日志字段 | 用来回答什么问题 | 本例 |
| --- | --- | --- |
| `sessionId` | 属于哪次会话？ | `s1` |
| `turn` | 回答的是哪个问题？ | `t1` |
| `id` | 具体是哪一条消息？ | `m1` / `m2` |
| `cwd` | 当时在哪个项目目录？ | `/work/mailer` |

在 `mail_plugin/watcher.py` 中实现下面的类。`content` 处理文本，`message` 生成带身份和工作目录的消息。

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

真实日志里，助手可能先说“正在查”，调用工具后才说“已接收”。这两句都标成 `assistant` 时，上面的简单规则就不够了。先按客户端的结束标记找出最终回复。遇到不同轮次交错的情况，要按轮次分别保存状态，参考[内置采集测试](../../../tests/unit/test_harness_watchers.py)。

## 采集任务怎么找到日志？ {#watch}

从下往上看清单。`watch_mail` 调用[采集步骤](../../../reme/steps/connector/harness_watch.py)，指定的 `mail_source` 决定去哪里找文件，`mail_log` 决定用哪个类读文件。默认从文件末尾开始，只收新内容。本例要读已经写好的两行，所以改成从头读。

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
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-plugin = "mail_plugin"

[tool.setuptools]
packages = ["mail_plugin"]

[tool.setuptools.package-data]
mail_plugin = ["plugin.yaml"]
```

## 离线跑两次 {#verify}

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

## 追加一轮，看看重启后从哪里接着读 {#resume}

每条 `reme start … job=watch_mail` 都是新进程。保持刚才的工作区，在同一个终端执行一次下面的命令。

```bash
cat >> sessions/mail.jsonl <<'JSONL'
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m3","role":"user","text":"Retry now?","time":"2026-01-02T09:01:00Z"}
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m4","role":"assistant","text":"Check delivery first","time":"2026-01-02T09:01:02Z"}
JSONL
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
python - <<'PY'
import json
with open("workspace/resource/mail_log/s1.jsonl") as f:
    ids = [json.loads(line)["message_id"] for line in f]
assert ids == ["m1", "m2", "m3", "m4"], ids
print(ids)
PY
```

这次又是 `files=1`，因为变动的是一个文件。打印出来的四个编号各出现一次。[进度文件](../../../reme/components/connector/harness/journal.py)像书签，记录读到了哪里。换工作区就换了书签。若能看到原文却没有摘要，先检查有没有运行整理任务。这里单独跑了采集。

## 接真实日志前还要检查什么？

1. 首轮检查 `resource/mail_log/` 和 auto_memory 的待处理批次，确认工作目录与消息身份。追加第二轮、重启、再次轮询，旧轮次不能重复。
2. 模拟写入失败和原日志截断，核对游标恢复、脱敏和长度限制。同一组采集器和收件箱应使用同一个文件系统。
3. 继续验证 Agent 对新来源的授权读取、上下文查询和清理。目前 [默认配置](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) 的会话路径与[资源清理代码](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) 显式列出了两个内置来源。以上清单只演示采集，新来源上线前需要补齐这些入口及测试。

如果日志里只有投递状态，没有用户和助手的一问一答，直接按[业务事件](./domain_context_agent.md)处理。准备把采集器交给同事时，先[检查安装包](./testing.md#wheel)，再用安装后的版本重跑上面的两轮日志。
