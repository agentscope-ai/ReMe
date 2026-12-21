# Contribute a Harness Connector

A harness is the tool hosting an agent session, such as Codex or Claude Code. Start by normalizing native events. See [Codex](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/codex.py) for duplicate projections and [Claude Code](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/connector/harness/claude_code.py) for interleaved turns.

In an isolated Python 3.11+ environment, run `python -m pip install -e ".[core]"` at the ReMe repository root. Move outside the checkout to create the sample project. Run all subsequent commands from `mail-sample/`.

```bash
mkdir -p mail-sample/mail_plugin mail-sample/sessions
cd mail-sample
touch mail_plugin/__init__.py
```

## Define a small input

Assume one session per JSONL file, sequential turns and one final reply per user message. Save these synthetic records under `sessions/mail.jsonl` in a sample root.

```jsonl
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

The first record’s `sessionId` identifies the session, so `mail.jsonl` can hold session `s1`. For ordinary JSONL without this field, ReMe uses the filename stem. A parser that changes `state["session_id"]` to a different value causes the file to count toward `failed_files`. End the last record with a newline.

## Parse events

Place this class in `mail_plugin/watcher.py`. The `content` helper handles text. The `message` helper includes identity and the working directory. Real sources with partial responses and tool events need correlation before emitting a final reply.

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

## Declare collection

Save the manifest as `mail_plugin/plugin.yaml`. Below, `MAIL_SAMPLE_ROOT` supplies the absolute sample root. With `start_at: beginning`, a fresh workspace reads existing records. The `agent_names` list selects which inboxes receive them.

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

Save the following as `pyproject.toml`.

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

## Run two offline polls

Save the following as `mail.yaml`.

```yaml
extends: default
plugins: [mail-plugin]
```

With `job=watch_mail`, the CLI runs a single local poll with other schedules off and no model calls. Set the sample root before validating and installing.

```bash
export MAIL_SAMPLE_ROOT="$PWD"
reme plugins validate .
python -m pip install -e .
reme plugins list --config mail.yaml
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
reme start config=mail.yaml job=watch_mail workspace_dir=./workspace
```

In a fresh workspace, expect `files=1` and `failed_files=0` on the first poll, then `files=0` and `failed_files=0`. Check `workspace/resource/mail_log/s1.jsonl` for exactly two messages, `m1` and `m2`. The adjacent `s1.cursor.json` tracks progress. If both polls read zero files, check the root, glob and final newline.

## Verify the boundaries

1. Inspect `resource/mail_log/` and the pending auto_memory batch. Check message identity and working directory. Append another turn, restart and poll again. Earlier turns should appear only once.
2. Simulate write failures and log truncation. Verify cursor recovery, redaction and length limits. The watcher and its inboxes must share a file system.
3. Test authorized source reads, context queries and cleanup. The [default preset](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) and [cleanup code](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) explicitly name two built-in sources. This manifest demonstrates collection only. Complete those integrations and tests before shipping a new source.
