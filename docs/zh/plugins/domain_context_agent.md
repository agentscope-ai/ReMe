# 领域 Context Agent

让 `auto-mail` 处理一条重复投递事件。模拟助手第一次发出提醒但暂不确认，第二次重试，第三次没有新输入。验证三次运行后只有一条提醒，无需连接邮箱或模型。

准备好[开发环境](../developers.md#next)，在仓库外运行以下命令。

```bash
mkdir -p auto-mail/src/reme_auto_mail auto-mail/tests
cd auto-mail
touch src/reme_auto_mail/__init__.py
```

## 1. 声明插件入口

在 `auto-mail/` 根目录创建 `pyproject.toml`。入口 `auto-mail` 指向可导入的 Python 包。将清单和任务模板都打进 wheel。

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-auto-mail"
version = "0.1"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
auto-mail = "reme_auto_mail"

[tool.setuptools.package-data]
reme_auto_mail = ["*.yaml"]
```

## 2. 采集一页事件

保存为 `src/reme_auto_mail/connector.py`。通过 `request.cursor` 续读，每页最多 `request.limit` 条。无变化返回 `None`。只推进游标时，返回空 `items` 和新 `next_cursor`。

```python
from reme.components.connector import BaseMessageConnector, FetchRequest, Page


class MailConnector(BaseMessageConnector):
    async def fetch(self, request: FetchRequest) -> Page | None:
        if request.cursor:
            return None
        event = {"id": "mail-42", "status": "duplicate_delivery", "copies": 2}
        return Page(items=[event], next_cursor={"last_id": event["id"]})
```

[收件箱](../../../reme/components/inbox/message.py)一起保存事件和采集位置。助手确认进度独立保存，上一批还没处理完也能继续采集。用事件流水号翻页，保留邮件编号串起故障和恢复，避免漏掉同一封邮件的新状态。

确认时，ReMe 会按队列 ID 核对整批已读消息的正文。如果插件在同一 ID 下更正了正文，这批消息会留到下次重新读取。新到的消息和排队时间的变化不会影响本批确认。

## 3. 定义 Agent 和默认任务

保存为 `src/reme_auto_mail/agent.py`。助手要用 `read_inbox` 读完这批消息，再返回 `completed`，ReMe 才会把它们标成已处理。

```python
from reme.components.context_agent import PluginContextAgent


class MailAgent(PluginContextAgent):
    """Review duplicate mail deliveries."""
```

在同一目录创建 `agent.yaml`。每个插件 Agent 必须在自己的提示词 YAML 中定义非空的 `task`。中文环境优先选择可选的 `task_zh`，缺少时使用 `task`。实例名决定记忆目录，本例为 `remefs://plugin/auto-mail/`。收件箱、配置与自定义任务自动保存在 `remefs://agents/plugin/auto-mail/`。

`MailAgent` 通过 `PluginContextAgent` 继承 `ContextAgent` 的后台角色。系统提示词已要求读取本批输入并把内容当作证据，因此任务里只需写投递规则。

```yaml
task: |-
  Record confirmed incidents in {memory_dir}/SUMMARY.md.
  Report confirmed duplicate deliveries to the user.
  Check pending and recently handled reminders before sending a new alert.
  Ignore timeouts without confirmation.
task_zh: |-
  把确认的故障记到 {memory_dir}/SUMMARY.md。
  仅对已确认的重复投递提醒用户。
  提交前对照待处理和近期已处理的提醒，跳过重复事件。
  单纯超时不提醒。
```

需要完整重写角色时，在同一个文件中定义 `system_prompt`，可用 `system_prompt_zh` 提供中文版。子类只写 `system_prompt` 时，中文环境也使用这份新内容。重写时记得保留读取本批输入的要求。ReMe 仍会检查助手是否读完了消息，并在角色说明后附上配置的技能列表。

## 4. 多久查一次？几条才开始处理？ {#schedule}

保存为 `src/reme_auto_mail/plugin.yaml`。`cron` 每五分钟启动一次任务，先采集再处理。`min_items: 1` 让一条事件就能进入处理流程。助手默认使用 `agent_wrapper.default`。详见[消息与调度](../inbox_scheduling.md)。

```yaml
backends:
  mail_events: reme_auto_mail.connector:MailConnector
  auto-mail: reme_auto_mail.agent:MailAgent

application_defaults:
  components:
    connector:
      mail_events: {backend: mail_events, inbox: auto-mail}
    inbox:
      auto-mail: {backend: message, min_items: 1}
    context_agent:
      auto-mail:
        backend: auto-mail
        personal_agent_id: remy
        job_tools: [read_inbox, shell, view_image, python, apply_patch, list_frontmatter, list_tags, update_frontmatter, search, traverse, manage_reminder]
        skills: [reme-fs-mcp, reme-record]
  jobs:
    run_auto_mail:
      backend: cron
      cron: "*/5 * * * *"
      steps:
        - {backend: collect_connector_step, connector: mail_events}
        - {backend: run_context_agent_step, context_agent: auto-mail}
```

`inbox` 和 `context_agent` 的实例名都用 `auto-mail`。`default` 提供模型和 `remy` 收件箱。`job_tools` 和 `skills` 分别选择工具与操作说明。无需调整 Codex 或 Claude 的会话接收方。

## 5. 离线验证重试和去重 {#verify}

在 `tests/test_mail.py` 替换模型回复，保留 Job、工具调用和文件读写。测试按正文查重，模拟三次运行。

| 调用 | 模拟助手做什么 | 为什么 |
| --- | --- | --- |
| `waiting` | 提交提醒，暂不确认 | 这批消息下次还会看到 |
| `completed` | 查到相同提醒，跳过发送 | 读完并确认这批消息 |
| `skipped` | 没有调用模型 | 已经没有新消息 |

```python
import asyncio

from reme import Application
from reme.config import resolve_app_config


def test_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("LLM_API_KEY", "offline")
    asyncio.run(replay(tmp_path))


async def replay(root):
    config = resolve_app_config(
        plugins=["auto-mail"], workspace_dir=str(root / "workspace"),
        log_config=False, log_to_file=False,
    )
    app = Application(**config)
    app.context.schedule_cron = False
    seen = []

    async def reply(query, **options):
        args = options["injected_job_kwargs"]
        inbox = await app.run_job("read_inbox", **args)
        event, = inbox.answer["items"]
        seen.append(event["id"])
        history = await app.run_job("manage_reminder", action="list", include_read_hours=24, **args)
        assert history.success
        content = f"Message {event['id']} was delivered twice. Pause retries?"
        if not any(row["content"] == content for row in history.answer):
            result = await app.run_job("manage_reminder", action="add", priority="P1", content=content, **args)
            assert result.success
        return {"status": "waiting" if len(seen) == 1 else "completed"}

    async with app:
        app.context.components["agent_wrapper"]["default"].reply = reply
        for expected in ("waiting", "completed", "skipped"):
            result = await app.run_job("run_auto_mail")
            assert result.success and result.answer["status"] == expected
        assert seen == ["mail-42", "mail-42"]
        notices = await app.run_job("manage_reminder", action="list", status="pending")
        assert len(notices.answer) == 1 and notices.answer[0]["source"] == "auto-mail"
```

```bash
reme plugins validate .
pip install -e .
python -m pytest tests -q
reme start 'plugins=["auto-mail"]' job=manage_agent action=get_task agent_name=auto-mail workspace_dir=./offline
```

预期结果是 `1 passed`，最后一条命令返回 `source` 为 `default` 的任务。`job=manage_agent` 只在本地执行一次，不启动定时采集。测试证明了重试和去重流程，模型能否正确判断还需单独评估。

## 6. 接入服务

可选。先[配置模型](../model_config.md)，再创建 `mail-demo.yaml`。此配置关闭内置会话采集，**会把模拟邮件事件发给模型**。

```yaml
extends: default
plugins: [auto-mail]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
```

```bash
reme start config=mail-demo.yaml workspace_dir=./demo
```

在终端二检查助手，等下一个五分钟调度点再查提醒。每个新工作区只产生一次事件，是否提醒取决于模型判断。

```bash
reme manage_agent action=list agent_name=auto-mail
reme manage_reminder action=list status=pending
```

## 换成真实数据，要改哪里？ {#adapt}

先改 `MailConnector.fetch`，让它从上次保存的位置继续取事件。如果只想改“哪些故障要提醒”，保留采集器，改 `agent.yaml` 里的任务说明。前面的测试替换了模型回复，只能验证重试流程。还要分别拿“只有超时”和“确认重复投递”试一遍，检查实际笔记和提醒。

如果还要结合别的数据判断，参考 [Auto Finance](../../../plugins/auto-finance/README.md)。[FinanceAgent.deliveries](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) 每次运行采样一次行情，再把消息和行情交给助手。邮件助手也可以在这一步补查投递回执。准备分享前，按[测试与打包](./testing.md)确认两个 YAML 文件都在安装包里。
