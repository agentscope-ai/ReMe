# 领域 Context Agent

“客户端超时”和“收件人收到了两封邮件”，哪一条值得提醒？邮件系统能提供事实，助手需要知道你关心什么。我们把这两件事分开写，采集器交出证据，任务说明告诉助手怎么判断。

用 `auto-mail` 处理一条模拟的邮件重复投递事件。第一次提交提醒后，助手说“还没处理完”，第二次重试，第三次没有新数据。最终收件箱里应该只有一条提醒。整个测试不连接邮箱或模型。

先在 ReMe 仓库根目录用 Python 3.11+ 的独立环境执行 `python -m pip install -e ".[core,dev]"`。随后在仓库外新建目录，下面的命令都在同一个环境中执行。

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
version = "0.1.0"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
auto-mail = "reme_auto_mail"

[tool.setuptools.package-data]
reme_auto_mail = ["*.yaml"]
```

## 2. 采集一页事件

将下面的代码保存为 `src/reme_auto_mail/connector.py`。真实来源可根据 `request.cursor` 续读，最多返回 `request.limit` 条字典。没有变化时返回 `None`。如果只需要推进游标，返回空的 `items` 和新的 `next_cursor`。

```python
from reme.components.connector import BaseConnector, FetchRequest, Page


class MailConnector(BaseConnector):
    async def fetch(self, request: FetchRequest) -> Page | None:
        if request.cursor:
            return None
        event = {"id": "mail-42", "status": "duplicate_delivery", "copies": 2}
        return Page(items=[event], next_cursor={"last_id": event["id"]})
```

这里有两份进度。[收件箱](../../../reme/components/inbox/message.py)把新事件和读取位置一起存好，所以下次采集知道从哪里继续。助手处理完才确认这批消息。即使上一批还没处理完，采集器仍能拉下一页，旧消息也会保留。

示例只发一次。真实系统里，42 号邮件后来可能恢复正常。用事件流水号翻页，把邮件编号留给助手关联前后变化。若只按邮件编号去重，就会把恢复消息也丢掉。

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

`cron` 决定什么时候来查，`min_items` 决定有几条消息才值得处理。默认[收件箱](../../../reme/components/inbox/batch.py)会等同一组攒够 5 条，或最早的一条等满 3600 秒，到时再由下一次运行处理。这里只有一条，设成 `1`，采集完就能在同一次运行里处理。

保存为 `src/reme_auto_mail/plugin.yaml`。`default` 预设提供模型、`remy` 个人收件箱和工具。每五分钟，ReMe 先取新消息，再让助手处理。`job_tools` 列出助手能使用的工具，`skills` 列出可参考的操作说明。

```yaml
backends:
  mail_events: reme_auto_mail.connector:MailConnector
  auto-mail: reme_auto_mail.agent:MailAgent

application_defaults:
  components:
    connector:
      mail_events: {backend: mail_events}
    inbox:
      auto-mail: {backend: message, min_items: 1}
    context_agent:
      auto-mail:
        backend: auto-mail
        agent_wrapper: default
        personal_agent_id: remy
        job_tools: [read_inbox, shell, view_image, python, apply_patch, list_frontmatter, list_tags, update_frontmatter, search, traverse, manage_reminder]
        skills: [reme-fs-mcp, reme-record]
  jobs:
    run_auto_mail:
      backend: cron
      cron: "*/5 * * * *"
      steps:
        - {backend: collect_connector_step, connector: mail_events, inbox: auto-mail}
        - {backend: run_context_agent_step, context_agent: auto-mail}
```

`inbox.auto-mail` 与 `context_agent.auto-mail` 必须同名。`manage_agent` 自动发现加载的 Agent。Codex 和 Claude 的 `agent_names` 决定谁接收编程会话，保持原样即可。

## 5. 离线验证重试和去重 {#verify}

在 `tests/test_mail.py` 中替换模型回复，保留真实的 Job、工具调用和文件读写。第一次写入后返回 `waiting`，第二次查到已提交的提醒，跳过重复发送并完成，第三次应跳过。

| 调用 | 模拟助手做什么 | 为什么 |
| --- | --- | --- |
| `waiting` | 提交提醒，暂不确认 | 这批消息下次还会看到 |
| `completed` | 查到相同提醒，跳过发送 | 读完并确认这批消息 |
| `skipped` | 没有调用模型 | 已经没有新消息 |

这里只模拟助手主动返回 `waiting`。查重靠测试里那段比较提醒内容的代码。真实服务还要考虑措辞变化、并发和超过 24 小时的重试。对外发送时可让接收方按唯一事件编号去重。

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
python -m pip install -e .
python -m pytest tests -q
reme start 'plugins=["auto-mail"]' job=manage_agent action=get_task agent_name=auto-mail workspace_dir=./offline
```

预期结果是 `1 passed`，最后一条命令返回 `source` 为 `default` 的任务。`job=manage_agent` 只在本地执行一次，不启动定时采集。测试证明了重试和去重流程，模型能否正确判断还需单独评估。

## 6. 接入服务

下面是可选步骤。先[配置模型](../configuration.md)，再把下面的文件保存为 `mail-demo.yaml`。关闭内置会话采集，保留邮件任务。模拟事件会发给模型。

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

在第二个终端检查 Agent，并在下一次五分钟调度后查看提醒。每个新工作区只产生一次样例事件。

```bash
reme manage_agent action=list agent_name=auto-mail
reme manage_reminder action=list status=pending
```

## 换成真实数据，要改哪里？ {#adapt}

先改 `MailConnector.fetch`，让它从上次保存的位置继续取事件。如果只想改“哪些故障要提醒”，保留采集器，改 `agent.yaml` 里的任务说明。前面的测试替换了模型回复，只能验证重试流程。还要分别拿“只有超时”和“确认重复投递”试一遍，检查实际笔记和提醒。

如果还要结合别的数据判断，参考 [Auto Finance](../../../plugins/auto-finance/README.md)。[FinanceAgent.deliveries](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) 每次运行采样一次行情，再把消息和行情交给助手。邮件助手也可以在这一步补查投递回执。准备分享前，按[测试与打包](./testing.md)确认两个 YAML 文件都在安装包里。
