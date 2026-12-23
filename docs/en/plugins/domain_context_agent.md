# Domain Context Agent

A timeout and a confirmed duplicate delivery mean different things. Let the connector report evidence and the agent task explain which events deserve attention.

Build `auto-mail` around one synthetic duplicate delivery. The first attempt submits a reminder but leaves the batch pending. The second retries it. The third finds no new data. Expect one reminder in total. The test needs neither an email account nor a model connection.

From the ReMe checkout, run `python -m pip install -e ".[core,dev]"` in an isolated Python 3.11+ environment. Move outside the checkout and keep that environment active for the remaining steps.

```bash
mkdir -p auto-mail/src/reme_auto_mail auto-mail/tests
cd auto-mail
touch src/reme_auto_mail/__init__.py
```

## 1. Declare the entry point

Create `pyproject.toml` at the root of `auto-mail/`. The `auto-mail` entry point names an importable Python package. Include both the manifest and the task template in the wheel.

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

## 2. Collect one page

Save this as `src/reme_auto_mail/connector.py`. A real source resumes from `request.cursor` and returns at most `request.limit` dictionaries. Return `None` when nothing changed. To advance just the cursor, return an empty `items` list with a new `next_cursor`.

```python
from reme.components.connector import BaseConnector, FetchRequest, Page


class MailConnector(BaseConnector):
    async def fetch(self, request: FetchRequest) -> Page | None:
        if request.cursor:
            return None
        event = {"id": "mail-42", "status": "duplicate_delivery", "copies": 2}
        return Page(items=[event], next_cursor={"last_id": event["id"]})
```

The [inbox](../../../reme/components/inbox/message.py) saves new events and the source cursor together. Processing has its own acknowledgement. Collection can fetch another page while older messages are still pending.

This sample emits once. In production, page by event sequence and keep the mail ID for relating changes. Deduplicating by mail ID alone could discard a later recovery.

## 3. Define the agent and its task

Save as `src/reme_auto_mail/agent.py`. Every Context Agent must read its inputs with `read_inbox` and return `completed` before acknowledgement.

```python
from reme.components.context_agent import PluginContextAgent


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

`cron` sets the polling schedule. The [inbox](../../../reme/components/inbox/batch.py) normally waits for five items in a group or an oldest item aged 3,600 seconds, then processes on the next run. With `min_items: 1` the single event is eligible immediately.

Save as `src/reme_auto_mail/plugin.yaml`. The `default` preset supplies the model, the `remy` personal inbox and the tools. A private job collects then processes events every five minutes. The agent explicitly selects the tools it needs to read the batch, maintain memory and manage reminders.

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

Give `inbox.auto-mail` and `context_agent.auto-mail` the same name. `manage_agent` discovers the loaded agent automatically. Leave the Codex and Claude `agent_names` unchanged so those connectors keep their existing recipients.

## 5. Test retries and deduplication offline {#verify}

Save this as `tests/test_mail.py`. Replace the model reply while exercising real jobs, tools and storage. The first attempt returns `waiting` after writing. The second finds the reminder, skips sending it again and completes. The third should skip.

| Call | Simulated action | Reason |
| --- | --- | --- |
| `waiting` | Submit a reminder, leave input pending | The next call sees the same event |
| `completed` | Find the reminder and skip sending | Finish reading and acknowledge |
| `skipped` | No model call | No work left |

Here the simulated assistant returns `waiting` deliberately. The test compares reminder text itself. Real deployments must handle wording changes, concurrency and retries beyond 24 hours. An external sender can deduplicate by unique event ID.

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

Expect `1 passed` and a task with `source` set to `default`. The last command runs one local job with scheduling off. This tests retries and deduplication. Evaluate the model’s decisions separately.

## 6. Run with a service

Optional. [Configure the model](../configuration.md), then save `mail-demo.yaml`. Disable built-in session watchers while keeping the mail job. The synthetic event will reach the model.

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

Check the agent from a second terminal and inspect reminders after the next five-minute tick. Each fresh workspace emits the sample event once.

```bash
reme manage_agent action=list agent_name=auto-mail
reme manage_reminder action=list status=pending
```

## What changes with real data? {#adapt}

Change `MailConnector.fetch` to resume from the last saved position. To change which incidents deserve alerts, edit the task in `agent.yaml` and keep the connector. The mocked reply tests retry behavior. Test the actual notes and alerts separately for a timeout and a confirmed duplicate.

To include extra evidence, see [Auto Finance](./auto-finance.md). [FinanceAgent.deliveries](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) samples prices once per run and supplies them alongside messages. A mail agent could retrieve delivery receipts here. Before sharing, [check that both YAML files ship](./testing.md).
