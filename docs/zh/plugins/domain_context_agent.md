# 领域 Context Agent

让 `auto-mail` 处理一条重复投递事件。模拟助手第一次发出提醒但暂不确认，第二次重试，第三次没有新输入。验证三次运行后只有一条提醒，无需连接邮箱或模型。

准备好[开发环境](../developers.md#next)，在仓库外运行以下命令。

```bash
mkdir -p auto-mail/src/reme_auto_mail/components auto-mail/tests
cd auto-mail
touch src/reme_auto_mail/__init__.py src/reme_auto_mail/components/__init__.py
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
dependencies = ["reme-ai[core]>=0.5,<0.6", "reme-app>=0.1,<0.2"]

[project.entry-points."reme.plugins"]
auto-mail = "reme_auto_mail"

[tool.setuptools.package-data]
reme_auto_mail = ["plugin.yaml", "components/*.yaml"]

[tool.pytest.ini_options]
asyncio_default_fixture_loop_scope = "function"
```

## 2. 采集一页事件

保存为 `src/reme_auto_mail/components/connector.py`。通过 `request.cursor` 续读，每页最多 `request.limit` 条。无变化返回 `None`。只推进游标时，返回空 `items` 和新 `next_cursor`。

```python
from reme_app import register
from reme.plugins.context.components.connector import BaseMessageConnector
from reme.plugins.context.schema import FetchRequest, Page


@register("mail_events")
class MailConnector(BaseMessageConnector):
    async def fetch(self, request: FetchRequest) -> Page | None:
        if request.cursor:
            return None
        event = {"id": "mail-42", "status": "duplicate_delivery", "copies": 2}
        return Page(items=[event], next_cursor={"last_id": event["id"]})
```

[收件箱](../../../reme/plugins/context/components/inbox/message.py)一起保存事件和采集位置。助手确认进度独立保存，上一批还没处理完也能继续采集。用事件流水号翻页，保留邮件编号串起故障和恢复，避免漏掉同一封邮件的新状态。

确认时，ReMe 会按队列 ID 核对本批选中的消息正文。如果插件在同一 ID 下更正了正文，这批消息会留到下次重新读取。新到的消息和排队时间的变化不会影响本批确认。

## 3. 定义 Agent 和默认任务

保存为 `src/reme_auto_mail/components/agent.py`。模型返回 `completed` 且授权和输入校验通过后，ReMe 会将整批消息标为已处理。

```python
from reme_app import register
from reme.plugins.context.components.agent import PluginContextAgent


@register("auto-mail")
class MailAgent(PluginContextAgent):
    """Review duplicate mail deliveries."""
```

在同一目录创建 `agent.yaml`。每个插件 Agent 必须在自己的提示词 YAML 中定义非空的 `task`。中文环境优先选择可选的 `task_zh`，缺少时使用 `task`。实例名决定记忆目录，本例为 `remefs://plugin/auto-mail/`。收件箱、配置与自定义任务自动保存在 `remefs://agents/auto-mail/`。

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

需要完整重写角色时，在同一个文件中定义 `system_prompt`，可用 `system_prompt_zh` 提供中文版。子类只写 `system_prompt` 时，中文环境也使用这份新内容。重写时保留用 `read_inbox` 读完本批输入的要求。运行时不检查阅读进度，漏读的消息在整批确认后也不会自动补发。配置的技能列表会出现在本批 `read_inbox` 工具的说明中。

## 4. 多久查一次？几条才开始处理？ {#schedule}

保存为 `src/reme_auto_mail/plugin.yaml`。`cron` 每五分钟启动一次任务，先采集再处理。采集器通过 `refs.recipient` 把事件交给 `auto-mail`。助手自己创建收件箱，`settings.inbox.min_items: 1` 表示收到一条事件即可处理。`refs.agent_wrapper: default` 让 `auto-mail` 使用默认后端配置。ReMe 为它配置独立的 Wrapper，绑定邮件助手的角色和下方的工具清单。详见[消息与调度](../inbox_scheduling.md)。

这里的 [`BaseMessageConnector`](../../../reme/plugins/context/components/connector/base.py) 每次指向一个接收方，用 `refs.recipient`。若同一轮会话要交给多个助手，改用 [Harness Connector](./harness_connector.md#watch) 的 `refs.recipients` 列表。

```yaml
requires:
  - context
backends:
  - components.connector
  - components.agent
defaults:
  components:
    connector:
      mail_events:
        backend: mail_events
        refs:
          recipient: auto-mail
    context_agent:
      auto-mail:
        backend: auto-mail
        settings:
          inbox:
            min_items: 1
          job_tools:
            - read_inbox
            - shell
            - view_image
            - python
            - apply_patch
            - list_frontmatter
            - list_tags
            - update_frontmatter
            - search
            - traverse
            - reminder_outbox
          skills:
            - reme-fs-mcp
            - reme-record
        refs:
          agent_wrapper: default
          skill_catalog: default
          personal: remy
  jobs:
    run_auto_mail:
      expose: false
      steps:
        - backend: collect_connector_step
          refs:
            connector: mail_events
        - backend: run_context_agent_step
          refs:
            context_agent: auto-mail
  schedules:
    record_mail:
      job: run_auto_mail
      cron: "*/5 * * * *"
```

## 5. 离线验证重试和去重 {#verify}

在 `tests/test_mail.py` 中，如果只关心重试和确认，可以直接模拟 `agent.agent_wrapper.reply()` 返回的状态。

这里还要验证提醒去重。测试用 `default_as`，通过 pytest 替换 AgentScope 公开的 `Agent.reply_stream()`，让模拟助手用本轮授权的工具读消息、查历史、发提醒。第一次只返回消息，第二次才发送完成事件。每轮结束后检查收件箱里始终只有一条提醒。插件本身可以继续用 `default`。

| 调用 | 模拟助手做什么 | 为什么 |
| --- | --- | --- |
| `waiting` | 提交提醒，暂不确认 | 这批消息下次还会看到 |
| `completed` | 查到相同提醒，跳过发送 | 读完并确认这批消息 |
| `skipped` | 没有调用模型 | 已经没有新消息 |

```python
import json

import pytest
from agentscope.agent import Agent
from agentscope.event import ReplyEndEvent
from agentscope.message import AssistantMsg, Usage

from reme import ReMe


@pytest.mark.asyncio
async def test_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("LLM_API_KEY", "offline")
    seen = []

    async def offline_reply(self, inputs, *, yield_final_msg):
        async def tool(name, **params):
            job = await self.toolkit.get_tool(f"reme_{name}")
            assert job is not None, name
            result = await job.call(**params)
            return json.loads(result.content[0].text)

        (event,) = (await tool("read_inbox"))["items"]
        seen.append(event["id"])
        history = await tool("reminder_outbox", action="list", include_read_hours=24)
        content = f"Message {event['id']} was delivered twice. Pause retries?"
        if not any(row["content"] == content for row in history):
            await tool("reminder_outbox", action="add", priority="P1", content=content)

        if len(seen) == 2:
            yield ReplyEndEvent(session_id=self.state.session_id, reply_id="mail", finished_reason="completed")
        if yield_final_msg:
            yield AssistantMsg(name="mail", content=[], usage=Usage(input_tokens=0, output_tokens=0))

    monkeypatch.setattr(Agent, "reply_stream", offline_reply)

    app = ReMe(config="default_as", plugins=["auto-mail"], workspace={"root": str(tmp_path / "workspace")})
    async with app:
        for expected in ("waiting", "completed", "skipped"):
            result = await app.call("run_auto_mail")
            assert result.success and result.answer["status"] == expected
            notices = await app.call("reminder_inbox", action="list", status="pending")
            assert notices.success
            (notice,) = notices.answer
            assert notice["source"] == "auto-mail" and "mail-42" in notice["content"]
    assert seen == ["mail-42", "mail-42"]
```

```bash
pip install -e .
reme config check config=default 'plugins=["auto-mail"]'
python -m pytest tests -q
reme run config=default 'plugins=["auto-mail"]' workspace.root=./offline manage_agent action=get_task agent_name=auto-mail
```

预期结果是 `1 passed`，最后一条命令返回 `source` 为 `default` 的任务。`reme run` 只在本地执行一次，不启动定时采集。测试证明了重试和去重流程，模型能否正确判断还需单独评估。

## 6. 接入服务

可选。先[配置模型](../model_config.md)，再创建 `mail-demo.yaml`。此配置关闭内置会话采集，**会把模拟邮件事件发给模型**。

```yaml
extends: default
plugins:
  - auto-mail
jobs:
  watch_codex:
    enabled: false
  watch_claude:
    enabled: false
```

```bash
reme start config=mail-demo.yaml workspace.root=./demo
```

在终端二检查助手，等下一个五分钟调度点再查提醒。每个新工作区只产生一次事件，是否提醒取决于模型判断。

```bash
reme manage_agent action=list agent_name=auto-mail
reme reminder_inbox action=list status=pending
```

## 换成真实数据，要改哪里？ {#adapt}

先改 `MailConnector.fetch`，让它从上次保存的位置继续取事件。如果只想改“哪些故障要提醒”，保留采集器，改 `agent.yaml` 里的任务说明。前面的测试替换了模型回复，只能验证重试流程。还要分别拿“只有超时”和“确认重复投递”试一遍，检查实际笔记和提醒。

如果还要结合别的数据判断，参考 [Auto Finance](../../../plugins/auto-finance/README.md)。[FinanceAgent.deliveries](../../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) 每次运行采样一次行情，再把消息和行情交给助手。邮件助手也可以在这一步补查投递回执。准备分享前，按[测试与打包](./testing.md)确认两个 YAML 文件都在安装包里。
