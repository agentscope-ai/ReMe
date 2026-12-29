# Harness Connector

A harness hosts conversations, as Codex and Claude Code do. Use four synthetic messages to verify that a new source ingests each message once across restarts. No model is needed.

Check the IDs in [`messages.jsonl`](#resume). Expect `m1, m2` after both the first scan and a replay, then `m1, m2, m3, m4` after appending a second turn and restarting.

Use the [development environment](../developers.md#next) and run this outside the repository. Stay in `mail-sample/` for the remaining steps.

```bash
mkdir -p mail-sample/mail_plugin/components mail-sample/sessions
cd mail-sample
touch mail_plugin/__init__.py mail_plugin/components/__init__.py
```

For one JSONL file per session, extend [BaseJsonlWatcher](../../../reme/plugins/context/components/connector/harness/base_jsonl.py), set `pattern` and implement `parse`. For SQLite, extend [BaseSQLiteWatcher](../../../reme/plugins/context/components/connector/harness/base_sqlite.py). See [Hermes](../../../reme/plugins/context/components/connector/harness/hermes.py) for session and record queries, session identity and decoding. Both inherit store and recipient agent bindings from [BaseHarnessWatcher](../../../reme/plugins/context/components/connector/harness/base.py). Each source’s [Journal](../../../reme/plugins/context/components/connector/harness/journal.py) tracks its cursor and delivers references. The shared [HarnessStore](../../../reme/plugins/context/components/resource_store/harness/store.py) stores messages and images per session.

## Define a small input

Assume one session per file with one question and one final answer per turn. Save this as `sessions/mail.jsonl` with a trailing newline.

```jsonl
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m1","role":"user","text":"Trace mail 42","time":"2026-01-02T09:00:00Z"}
{"sessionId":"s1","turn":"t1","cwd":"/work/mailer","id":"m2","role":"assistant","text":"Accepted before timeout","time":"2026-01-02T09:00:02Z"}
```

The first `sessionId` gives session `s1`. The [collector](../../../reme/plugins/context/components/connector/harness/journal.py) checks that `state["session_id"]` matches. For logs without the field, adapt the parser to the collector’s fallback, the file stem `mail`.

## Which records should you keep? {#parse}

| Field | Question | Example |
| --- | --- | --- |
| `sessionId` | Which conversation? | `s1` |
| `turn` | Which question? | `t1` |
| `id` | Which message? | `m1` / `m2` |
| `cwd` | Which working directory? | `/work/mailer` |

Implement [`parse`](../../../reme/plugins/context/components/connector/harness/base.py) in `mail_plugin/components/watcher.py`. Remember the user’s turn ID and match the final reply to it.

```python
from reme.plugins.context.components.connector.harness import BaseJsonlWatcher, content, message
from reme_app import register

@register("mail_log")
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

A real `assistant` event can also indicate progress or tool use. Check the source’s completion signal. See [Codex event handling](../../../reme/plugins/context/components/connector/harness/codex.py) and [Claude Code overlapping turns](../../../reme/plugins/context/components/connector/harness/claude_code.py).

## How does the job find the log? {#watch}

Save `mail_plugin/plugin.yaml`. Read existing logs with `start_at: beginning`. Use `refs.recipients` to select the agents that receive new messages. Each owns its inbox.

```yaml
requires:
  - context
backends:
  - components.watcher
defaults:
  components:
    connector:
      mail_source:
        backend: mail_log
        settings:
          root: ${MAIL_SAMPLE_ROOT}
          start_at: beginning
        refs:
          store: harness
          recipients:
            - auto_memory
  jobs:
    watch_mail:
      expose: false
      steps:
        - backend: collect_connector_step
          refs:
            connector: mail_source
  schedules:
    poll:
      job: watch_mail
      cron: "* * * * *"
```

Save the entry point and packaging rules in `pyproject.toml`.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-plugin"
version = "0.1"
dependencies = ["reme-ai[core]>=0.5,<0.6", "reme-app>=0.1,<0.2"]

[project.entry-points."reme.plugins"]
mail-plugin = "mail_plugin"

[tool.setuptools]
packages = ["mail_plugin", "mail_plugin.components"]

[tool.setuptools.package-data]
mail_plugin = ["plugin.yaml"]
```

## Run two offline polls {#verify}

Save the following as `mail.yaml`. Include `mail_log` in the shared store’s source list so both collection and cleanup cover the new directory. Keep the existing sources when replacing the list.

```yaml
extends: default
plugins:
  - mail-plugin
jobs:
  watch_mail:
    expose: true
components:
  resource_store:
    harness:
      settings:
        sources:
          - codex
          - claude_code
          - openclaw
          - hermes
          - mail_log
```

Set `expose: true` for CLI access. Each `reme run` invokes the Job once, without starting schedules or a model.

```bash
export MAIL_SAMPLE_ROOT="$PWD"
pip install -e .
reme config check config=mail.yaml
reme run config=mail.yaml workspace.root=./workspace watch_mail
reme run config=mail.yaml workspace.root=./workspace watch_mail
```

In a fresh workspace, expect `files=1` and `failed_files=0` on the first poll, then `files=0` and `failed_files=0`. Check `workspace/resource/mail_log/s1/messages.jsonl` for exactly two messages, `m1` and `m2`. The adjacent `cursor.json` tracks progress. If both polls read zero files, check the root, glob and final newline.

## Append a turn and check restart behavior {#resume}

Each `reme run … watch_mail` runs in a new process. In the same terminal and workspace, append a turn and verify the result.

```bash
cat >> sessions/mail.jsonl <<'JSONL'
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m3","role":"user","text":"Retry now?","time":"2026-01-02T09:01:00Z"}
{"sessionId":"s1","turn":"t2","cwd":"/work/mailer","id":"m4","role":"assistant","text":"Check delivery first","time":"2026-01-02T09:01:02Z"}
JSONL
reme run config=mail.yaml workspace.root=./workspace watch_mail
python - <<'PY'
import json
with open("workspace/resource/mail_log/s1/messages.jsonl") as f:
    ids = [json.loads(line)["message_id"] for line in f]
assert ids == ["m1", "m2", "m3", "m4"], ids
print(ids)
PY
```

Expect `files=1` again, with each of the four IDs appearing once. `cursor.json` stores the reading position. This job only collects messages, so it produces no summary.

## Before using real logs

1. Inspect `resource/mail_log/` and the pending auto_memory batch. Check message identity and working directory. Append another turn, restart and poll again. Earlier turns should appear only once.
2. Simulate write failures and log truncation. Verify cursor recovery, redaction and length limits. The watcher and its recipient agents must share a file system.
3. Test authorized source reads, context queries and cleanup. Change a selected turn after the agent saves a note and before acknowledgement. Verify that the inbox refuses to acknowledge the batch and the note stays in place.

For delivery events without a user and assistant conversation, use a [domain agent](./domain_context_agent.md). Before sharing this watcher, [inspect the wheel](./testing.md#wheel) and replay both turns with the installed copy.
