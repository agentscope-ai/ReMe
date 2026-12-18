# Contribute a Harness Connector

A harness is the tool hosting an agent session, such as Codex or Claude Code. Start by normalizing native events. See [Codex](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/codex.py) for duplicate projections and [Claude Code](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/claude_code.py) for interleaved turns.

## Define a small input

Assume one session per JSONL file, sequential turns and one final reply per user message. Save these synthetic records under `sessions/s1.jsonl` in a sample root.

```jsonl
{"session":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"session":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

## Parse events

Place this class in `mail_plugin/watcher.py`. The `content` helper handles text. The `message` helper includes identity and the working directory. Real sources with partial responses and tool events need correlation before emitting a final reply.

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

## Declare collection

Use this minimal collection manifest with `default`. [Register the package](./index.md) as `mail_plugin` and supply the actual absolute sample root. Replay only in an isolated workspace.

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

Create `pyproject.toml` at the example root. Save the manifest as `mail_plugin/plugin.yaml` and add an empty `mail_plugin/__init__.py`.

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

Enable the plugin in a separate host configuration. [Isolate both built-in log roots](../configuration.md) before loading it.

```yaml
extends: default
plugins: [mail-plugin]
```

## Verify the boundaries

1. Inspect `resource/mail_log/` and the pending auto_memory batch. Check message identity and working directory. Append another turn, restart and poll again. Earlier turns should appear only once.
2. Simulate write failures and log truncation. Verify cursor recovery, redaction and length limits. The watcher and its inboxes must share a file system.
3. Test authorized source reads, context queries and cleanup. The [default preset](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) and [cleanup code](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) explicitly name two built-in sources. This manifest demonstrates collection only. Complete those integrations and tests before shipping a new source.
