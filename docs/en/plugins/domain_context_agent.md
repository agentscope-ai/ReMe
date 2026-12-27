# Domain Context Agent

Give `auto-mail` one duplicate-delivery event. A mock agent posts a reminder, retries the unacknowledged batch, then finds no new input. Verify that three runs leave one reminder without connecting to a mailbox or model.

Use the [development environment](../developers.md#next) and run this outside the repository.

```bash
mkdir -p auto-mail/src/reme_auto_mail/components auto-mail/tests
cd auto-mail
touch src/reme_auto_mail/__init__.py src/reme_auto_mail/components/__init__.py
```

## 1. Declare the entry point

Create `pyproject.toml` at the root of `auto-mail/`. The `auto-mail` entry point names an importable Python package. Include both the manifest and the task template in the wheel.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-auto-mail"
version = "0.1"
dependencies = ["reme-ai[core]>=0.5,<0.6"]

[project.entry-points."reme.plugins"]
auto-mail = "reme_auto_mail"

[tool.setuptools.package-data]
reme_auto_mail = ["plugin.yaml", "components/*.yaml"]
```

## 2. Collect one page

Save as `src/reme_auto_mail/components/connector.py`. Resume at `request.cursor` and return at most `request.limit` items. Return `None` for no change, or empty `items` with a new `next_cursor` to advance only the cursor.

```python
from reme.app import register
from reme.plugins.context.components.connector import BaseMessageConnector
from reme.plugins.context.schema.message import FetchRequest, Page


@register("mail_events")
class MailConnector(BaseMessageConnector):
    async def fetch(self, request: FetchRequest) -> Page | None:
        if request.cursor:
            return None
        event = {"id": "mail-42", "status": "duplicate_delivery", "copies": 2}
        return Page(items=[event], next_cursor={"last_id": event["id"]})
```

The [inbox](../../../reme/plugins/context/components/inbox/message.py) saves events and the collection cursor together. Acknowledgement is separate, so collection can continue with work pending. Page by event sequence and use the mail ID to connect failures and recoveries.

Before acknowledging a batch, ReMe checks that each queue ID still holds the message the agent read. If a plugin corrects a message under the same ID, the batch stays queued for a fresh read. New arrivals and changes to queue timestamps do not interfere with acknowledgement.

## 3. Define the agent and its task

Save as `src/reme_auto_mail/components/agent.py`. Every Context Agent must read its inputs with `read_inbox` and return `completed` before acknowledgement.

```python
from reme.app import register
from reme.plugins.context_agent.components.agent.plugin import PluginContextAgent


@register("auto-mail")
class MailAgent(PluginContextAgent):
    """Review duplicate mail deliveries."""
```

Place `agent.yaml` beside `agent.py`. Each plugin agent must supply its own non-empty `task` in its prompt YAML. Chinese configurations prefer the module’s optional `task_zh` and fall back to its `task`. The instance name selects the memory directory, here `remefs://plugin/auto-mail/`. Its inbox, configuration and task override automatically use `remefs://agents/plugin/auto-mail/`.

`MailAgent` inherits the background role from `ContextAgent` through `PluginContextAgent`. The role already requires reading the batch and treating its contents as evidence. The task only needs the delivery rules.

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

To replace the entire role, define `system_prompt` in the same file, optionally with `system_prompt_zh`. If you supply only `system_prompt`, Chinese sessions use that text too. Include the required Inbox read in the new role. ReMe still checks the read before acknowledging the batch and appends the configured Skill list to the role.

## 4. How often to poll and when to process {#schedule}

Save as `src/reme_auto_mail/plugin.yaml`. Every five minutes `cron` starts collection followed by processing. With `min_items: 1`, a single event qualifies. The agent uses `agent_wrapper.default` unless you specify another wrapper. See [Messages and scheduling](../inbox_scheduling.md).

```yaml
requires:
  - context-agent
backends:
  - components.connector
  - components.agent
defaults:
  components:
    connector:
      mail_events:
        backend: mail_events
        refs:
          store: auto-mail
    inbox:
      auto-mail:
        backend: message
        settings:
          min_items: 1
    context_agent:
      auto-mail:
        backend: auto-mail
        settings:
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
          inbox: auto-mail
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
    record:
      job: run_auto_mail
      cron: "*/5 * * * *"
```

## 5. Test retries and deduplication offline {#verify}

In `tests/test_mail.py`, replace the model reply while exercising the real job, tools and file writes. Check for duplicate content over three runs.

| Call | Simulated action | Reason |
| --- | --- | --- |
| `waiting` | Submit a reminder, leave input pending | The next call sees the same event |
| `completed` | Find the reminder and skip sending | Finish reading and acknowledge |
| `skipped` | No model call | No work left |

```python
import asyncio

from reme import ReMe
from reme.plugins.context_agent.runtime.tools import invoke_tool


def test_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("LLM_API_KEY", "offline")
    asyncio.run(replay(tmp_path))


async def replay(root):
    app = ReMe(plugins=["auto-mail"], workspace={"root": str(root / "workspace")})
    seen = []

    async def reply(query, **options):
        args = wrapper._session_options(options)["injected_job_kwargs"]

        async def tool(name, **params):
            result = await invoke_tool(app.job_manager.jobs[name], params, args, {name})
            assert result.success, result.metadata
            return result.answer

        event, = (await tool("read_inbox"))["items"]
        seen.append(event["id"])
        history = await tool("reminder_outbox", action="list", include_read_hours=24)
        content = f"Message {event['id']} was delivered twice. Pause retries?"
        if not any(row["content"] == content for row in history):
            await tool("reminder_outbox", action="add", priority="P1", content=content)
        return {"status": "waiting" if len(seen) == 1 else "completed"}

    async with app:
        wrapper = await app.component("agent_wrapper")
        wrapper.reply = reply
        for expected in ("waiting", "completed", "skipped"):
            result = await app.call("run_auto_mail")
            assert result.success and result.answer["status"] == expected
        assert seen == ["mail-42", "mail-42"]
        notices = await app.call("reminder_inbox", action="list", status="pending")
        assert len(notices.answer) == 1 and notices.answer[0]["source"] == "auto-mail"
```

```bash
pip install -e .
reme config check 'plugins=["auto-mail"]'
python -m pytest tests -q
reme run 'plugins=["auto-mail"]' workspace.root=./offline manage_agent action=get_task agent_name=auto-mail
```

Expect `1 passed` and a task with `source` set to `default`. The last command runs one local job with scheduling off. This tests retries and deduplication. Evaluate the model’s decisions separately.

## 6. Run with a service

Optional. [Configure a model](../model_config.md) and save the following as `mail-demo.yaml`. Built-in session capture is disabled. **The model will receive the simulated mail event.**

```yaml
plugins:
  - auto-mail
```

```bash
reme start config=mail-demo.yaml workspace.root=./demo
```

In terminal two, check the agent and inspect reminders after the next five-minute tick. Each fresh workspace produces one event. The model decides whether to send a reminder.

```bash
reme manage_agent action=list agent_name=auto-mail
reme reminder_inbox action=list status=pending
```

## What changes with real data? {#adapt}

Change `MailConnector.fetch` to resume from the last saved position. To change which incidents deserve alerts, edit the task in `agent.yaml` and keep the connector. The mocked reply tests retry behavior. Test the actual notes and alerts separately for a timeout and a confirmed duplicate.

To include extra evidence, see [Auto Finance](./auto-finance.md). [FinanceAgent.deliveries](../../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) samples prices once per run and supplies them alongside messages. A mail agent could retrieve delivery receipts here. Before sharing, [check that both YAML files ship](./testing.md).
