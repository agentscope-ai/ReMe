# Harness Connector

Your coding assistant logged a question about message 42 and a reply from the server. How can ReMe connect the two and avoid importing them twice? Try it with two lines and no model.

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

## Which records should you keep? {#parse}

Think of [parse](../../../reme/components/connector/harness/base.py) as a line-by-line translator. Save the turn ID with the question and check it when the reply arrives.

| Field | Question | Example |
| --- | --- | --- |
| `sessionId` | Which conversation? | `s1` |
| `turn` | Which question? | `t1` |
| `id` | Which message? | `m1` / `m2` |
| `cwd` | Which working directory? | `/work/mailer` |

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

If both “Checking” and “Accepted” have the assistant role, use the client’s completion marker to identify the final answer. Keep separate state for interleaved turns. See the [watcher tests](../../../tests/unit/test_harness_watchers.py).

## How does the job find the log? {#watch}

Read the manifest from the bottom. The [watch step](../../../reme/steps/connector/harness_watch.py) in `watch_mail` uses `mail_source` for the directory and `mail_log` for the parser. New watchers normally start at the end. Choose the beginning to read existing lines.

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
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-plugin = "mail_plugin"

[tool.setuptools]
packages = ["mail_plugin"]

[tool.setuptools.package-data]
mail_plugin = ["plugin.yaml"]
```

## Run two offline polls {#verify}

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

## Append a turn and check restart behavior {#resume}

Each one-shot job runs in a new process. Run this block once in the same terminal using the same workspace.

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

Expect `files=1` because one file changed, and four distinct IDs. The [cursor](../../../reme/components/connector/harness/journal.py) acts like a bookmark tied to this workspace. Seeing the transcript without a summary is expected when running collection alone.

## Before using real logs

1. Inspect `resource/mail_log/` and the pending auto_memory batch. Check message identity and working directory. Append another turn, restart and poll again. Earlier turns should appear only once.
2. Simulate write failures and log truncation. Verify cursor recovery, redaction and length limits. The watcher and its inboxes must share a file system.
3. Test authorized source reads, context queries and cleanup. The [default preset](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) and [cleanup code](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/connector/cleanup_resource.py) explicitly name two built-in sources. This manifest demonstrates collection only. Complete those integrations and tests before shipping a new source.

For delivery events without a user and assistant conversation, use a [domain agent](./domain_context_agent.md). Before sharing this watcher, [inspect the wheel](./testing.md#wheel) and replay both turns with the installed copy.
