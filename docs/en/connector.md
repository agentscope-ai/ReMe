# Capture sessions

ReMe supports Codex, Claude Code, OpenClaw and Hermes. ReMe reads new messages in the directories you select and passes completed turns to background agents. Capture works without a skill. To let your chat client look up notes too, [connect your agent](./quick_start_agent.md).

## Choose the log directories {#start}

[Configure the model](./quick_start_context.md#model) that will organize conversations. **Conversations in the selected directories may be sent to that model.** For manual notes and queries alone, use `reme start config=file_system`.

Codex and Claude Code are enabled by default. OpenClaw and Hermes are opt-in. Logs must be readable on the service host. For remote development, check which machine actually stores them.

| Client | Default root | Files relative to root | Environment variable |
| --- | --- | --- | --- |
| Codex | `~/.codex/sessions` | `*/*/*/rollout-*.jsonl` | `REME_CODEX_SESSIONS` |
| Claude Code | `~/.claude/projects` | `*/*.jsonl` | `REME_CLAUDE_PROJECTS` |
| OpenClaw | `~/.openclaw/agents` | `*/agent/openclaw-agent.sqlite` | `REME_OPENCLAW_AGENTS` |
| Hermes | `~/.hermes` | `state.db` | `REME_HERMES_HOME` |

[Choose which default sources to keep at startup](./quick_start_context.md#start). **Changing one `root` leaves the other source enabled.** For Codex only, add `jobs.connector-harness.watch_claude.enabled=false`. For Claude Code only, add `jobs.connector-harness.watch_codex.enabled=false`.

For example, use AgentScope to process Codex conversations in a specific directory.

```bash
reme start config=default_as jobs.connector-harness.watch_claude.enabled=false \
  components.connector.connector-harness.local_codex.settings.root=/data/codex/sessions
```

For `/data/codex/sessions/2026/06/01/rollout-demo.jsonl`, stop at `sessions`. CLI options override environment variables. Use a new workspace when switching sources to avoid reusing the previous reading position.

## Enable OpenClaw and Hermes {#sqlite}

**OpenClaw and Hermes are off by default.** Setting a directory only tells ReMe where to look. Choose one command to start capture. If ReMe is already running, stop the existing service first.

::: code-group

```bash [Add OpenClaw]
reme start jobs.connector-harness.watch_openclaw.enabled=true
```

```bash [Add Hermes]
reme start jobs.connector-harness.watch_hermes.enabled=true
```

```bash [All four sources]
reme start jobs.connector-harness.watch_openclaw.enabled=true jobs.connector-harness.watch_hermes.enabled=true
```

```bash [OpenClaw and Hermes only]
reme start jobs.connector-harness.watch_codex.enabled=false jobs.connector-harness.watch_claude.enabled=false \
  jobs.connector-harness.watch_openclaw.enabled=true jobs.connector-harness.watch_hermes.enabled=true
```

:::

The first three commands keep Codex and Claude Code enabled. For OpenClaw alone or Hermes alone, use the last command and omit the other source’s `enabled=true` argument. You can also [save these settings in YAML](./configuration.md#roots).

Set `components.connector.connector-harness.local_openclaw.settings.root` to the `agents` directory. ReMe reads the regular SQLite database for each agent. The agent name prefixes the session ID so `main.s42` and `work.s42` stay separate. Archived JSONL, incognito databases and PostgreSQL are outside this watcher’s scope.

Set `components.connector.connector-harness.local_hermes.settings.root` to one Hermes profile directory containing `state.db`. To select a different profile, set `REME_HERMES_HOME` before starting ReMe, for example `REME_HERMES_HOME=/data/hermes/profiles/work`. Both watchers read only committed rows. By default the first poll skips completed historical turns. To [import history](#history), set the corresponding component’s `start_at` to `beginning`.

## What gets captured when I use a skill? {#skill-input}

ReMe keeps the user's request and the assistant's reply. Each watcher uses its source format to identify automatically supplied instructions. Collection leaves client logs and previously saved messages in place.

| Source | Handling |
| --- | --- |
| Codex | Excludes skill instructions marked `skills.selected_skill_instructions` and child agent notifications marked `multi_agent.subagent_notification`. Keeps typed commands, pasted text and additional requests in the same message. Keeps the original text if labels are missing or their count differs from the block count. |
| Claude Code | Keeps `claude -p` input that matches the turn's prompt ID and marks it with `turn_origin: "sdk"`. Programs can also submit these requests. Skips accompanying `isMeta` instructions and task notifications. |
| Hermes | Extracts the command and arguments from complete skill messages before truncation. Keeps text after automatic skill loads and preserves image order. Once the user instruction begins, even a trailing `[Runtime note: …]` is kept because it could be quoted text. Unrecognized messages stay intact. |
| OpenClaw | Skips tool results, internal system messages and messages from other sessions. Keeps content recorded as ordinary user text. |

When a child agent notifies Codex after a turn ends, the parent’s progress updates and replies stay in the transcript. If the user follows up, the new memory task covers the first visible user message through the final answer. Without new user input, the watcher queues no task. Previously delivered ranges stay unchanged.

## Finish a turn and check three stages {#check}

Wait for startup, then chat in your client. For example, “Email 42 arrived, but the client timed out. What two things should we verify before retrying?” Wait for the final reply. The default service checks logs every minute. Processing and indexing take additional time.

Run these in terminal two. Replace `codex` in the first command with `claude_code`, `openclaw` or `hermes` for the other sources.

```bash
reme shell cmd="ls remefs://resource/codex | head -n 5"
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

| Check | How to read the result |
| --- | --- |
| Captured? | The first command samples filenames, with no guarantee of recency. If the directory is missing, verify nesting, read access and new log entries. |
| Processing? | `has_pending` indicates outstanding input and `running` indicates execution. Both can be `false` if processing has finished. |
| Published? | Find the matching `harness` and `session_id` and read `summary`. If missing, [filter or page through results](./context.md#list-context) and [check agent status](./manage_agent.md#status). |

If a tool is running or the client is waiting for confirmation or clarification, finish the turn. A captured file may contain partial messages before an agent gets a complete turn.

![Capture progress and individual agents’ processing progress](../figure/reme5/pipeline.svg)

## Why are earlier conversations missing? {#history}

By default, the first scan skips completed turns (`start_at=end`). An open turn can still receive its reply. ReMe saves the initial boundary and resumes each session separately on restart. A missing or damaged cursor pauses only the affected session.

**OpenClaw and Hermes (SQLite).** When a skipped message has a stable ID (OpenClaw `id` or Hermes `message_uid`), ReMe keeps it out of the inbox even if the client inserts it again at a new position in the same session. An ID conflict pauses collection for that session only.

**Codex and Claude Code (JSONL).** When a log is replaced, ReMe checks the turns and messages again. The cursor keeps individual fingerprints for the latest 64 skipped messages and a single digest for the earlier sequence. ReMe can rebuild a lookup of earlier message IDs from the approved log. Replaying the same history or appending an old message again leaves it out of the inbox. If the earlier sequence changes or ends before it can be verified, collection pauses for that file. Keep the original log and cursor together when investigating a pause.

To import approved history from the beginning, use a fresh workspace and a separate directory containing just those logs, with the nesting shown above. For Codex alone, save this as `history.yaml` and replace `root`. Start with a small sample. Larger imports may require more model calls.

```yaml
extends: default
components:
  connector:
    connector-harness.local_codex:
      settings:
        root: /data/approved/sessions
        start_at: beginning
jobs:
  connector-harness.watch_claude:
    enabled: false
```

Stop any service using the same port. To import only Claude Code history, replace `local_codex` with `local_claude`, point `root` at the approved projects directory and disable `watch_codex` in place of `watch_claude`.

```bash
reme start config=history.yaml workspace.root=./history-workspace
```

## When a JSONL source is unavailable or a record is too large {#recovery}

Codex and Claude Code report `source_ready=false` while the log directory is missing. A saved cursor takes priority when the directory returns. With `start_at=end` on an uninitialized source, ReMe records the time of the first missing scan, including across restarts. At first discovery it treats files last modified by that time as history. If the file system reports that the directory itself already existed, all its initial contents count as history. Mount existing logs before startup when timestamps are unreliable or files may change while disconnected.

Codex and Claude Code watch the directory at the configured path. If you move it and create a new directory there, ReMe switches to the new directory and discards uncommitted records from the old one. If a symbolic link replaces the directory, collection pauses with `source_ready=false`. When a real directory returns, collection resumes from saved positions.

Each JSONL record can occupy **20 MiB (20,971,520 bytes) including the newline** by default. If replay encounters a larger record, the affected file pauses. Check `failed_files` and the warning for the file name. Other sessions can continue.

1. Check the size and contents of the record. A higher limit can increase memory use.
2. Restart with the same workspace, source root and settings. Raise only the affected connector's `max_record_bytes`. For a record up to 24 MiB, add `components.connector.connector-harness.local_claude.settings.max_record_bytes=25165824` to your start command. For Codex, use `local_codex`.
3. Verify that the file resumes and the original open turn receives its reply. Keep the original logs, baseline and cursor files intact. Deleting a cursor will not reimport history.

If a write stops between saving a session copy and its metadata, the inbox keeps earlier turns queued. The watcher replays the source to verify the pending bytes before delivery resumes.

<a id="retention"></a>

## How long are copies kept?

Client logs stay in place. Each session has its own folder at `remefs://resource/<harness>/<session_id>/`. It contains the processed messages in `messages.jsonl` and the session’s attachments in `images/`. Redaction can miss sensitive details. Review the selected directories first.

By default, ReMe keeps up to **2,000 characters** per user message. For longer messages, it keeps the first and last 1,000 characters. Assistant progress updates and final replies each have a 1,000-character limit, keeping 500 at each end. ReMe counts text after redaction and adds the omission notice separately. Setting `max_message_chars` to a positive integer for a source applies that limit to all roles from that source. Changes affect only newly collected messages.

The [default preset](../../reme/builtin/config/default.yaml) runs [cleanup](../../reme/plugins/connector_harness/components/store/cleanup.py) daily at 03:00. Active sessions and sessions with pending inbox entries are protected. Images expire seven days after the last message referencing them. Transcripts expire 90 days after their last modification, together with any remaining attachments. ReMe keeps `cursor.json` and `meta.json` to resume collection and detect expired citations. Summaries and notes remain available. If cleanup stops midway, ReMe retains the identity of the old copy until every inbox has removed its receipts. The next cleanup finishes that work before collection can resume for the session.

Before deleting a Codex or Claude Code transcript, ReMe saves the message count and an ordered digest in the cursor. If the client replaces the log, ReMe verifies that history before delivering new turns. A changed or incomplete history pauses collection for that file. Replacing a log with an identical copy cannot restore expired messages or images.

Before saving the first copy of a session, ReMe checks known write limits and records the files it plans to create in `meta.json`. A failed first cursor write is retried. If the cursor was saved but clearing temporary metadata failed, ReMe reports the error and resumes from that cursor on the next poll. Even if the source log disappears, cleanup applies the same retention periods to verified copies from the failed attempt. It preserves pre-existing files, user edits and evidence needed by pending inbox entries.

When appending to an existing session, ReMe records new attachments in `meta.json` before writing them. If collection stops mid-write, the previous transcript and cursor remain the basis for verification. After replay, cleanup still covers the new attachments and leaves identical files that were already there untouched.

See [Data collection](./data_collection.md) for turn detection or [Harness Connector](./plugins/harness_connector.md) to support another log format.
