# Data collection

A user tells Codex that the server accepted email 42 and the team should keep one retry. How does ReMe know the discussion is complete? After a restart, how does it avoid treating last week’s conversation as new?

Collection tracks two positions. The **byte offset in the harness log** lets the reader resume. **Line ranges in the ReMe transcript** let multiple agents refer to the same evidence.

![The collector saves a source cursor and each agent acknowledges its own inputs](../figure/reme5/pipeline.svg)

## Where reading starts

The [default preset](../../reme/builtin/config/default.yaml) checks Codex and Claude Code logs at startup and polls once a minute. On first use, `start_at=end` records the ends of existing logs so subsequent additions enter processing. On restart, the reader resumes from a valid saved cursor.

The [watcher](../../reme/components/connector/harness/base.py) passes the configured local directory to Rust. The [scanner](../../rust/src/watcher/scanner.rs) detects changes and the [JSONL reader](../../rust/src/watcher/jsonl.rs) returns complete records. A partially written line waits for the remaining bytes.

The input is an authorized local log directory. Changing the storage backend does not move the logs your client writes. Check the directories and the model provider’s data handling before enabling [session capture](./connector.md).

## A log line and a completed turn

Logs can contain user input, progress reports, tool events and final answers. Each connector interprets its own events before passing messages to a [shared journal](../../reme/components/connector/harness/journal.py).

| Source | Completion signal | Avoiding premature delivery |
| --- | --- | --- |
| [Codex](../../reme/components/connector/harness/codex.py) | Final responses and task completion events | An asynchronous question marked `final_answer` still counts as commentary |
| [Claude Code](../../reme/components/connector/harness/claude_code.py) | An assistant reply with stop reason `end_turn` | Intermediate replies remain progress messages |

The journal delivers a reference to a complete turn only after a final answer appears. A growing log alone does not mean a turn is ready.

## What the workspace keeps

For session `codex/s42`, the default workspace has three kinds of records.

| Relative path | Purpose |
| --- | --- |
| `resource/codex/s42.jsonl` | Normalized messages, one per line |
| `resource/codex/s42.session.json` | Source identity, generation and validation data |
| `resource/codex/s42.cursor.json` | Committed source position for the next poll |

Text goes through [redaction](../../reme/components/connector/harness/redaction.py) and a length limit. By default each message retains up to 1,000 text characters. Longer messages keep both ends and record the omitted count. Supported images go under `resource/images/`. Verify any critical details missing from an excerpt against the authorized original log.

A reference with `ranges=[[8,10]]` points to lines 8 through 10 of the workspace copy. A turn can span several ranges. The [transcript](../../reme/components/connector/harness/sessions.py) uses `generation` to keep old line numbers from identifying unrelated content after replacement.

## Recovery after an interruption

The collector saves messages and metadata, delivers references to the configured inboxes, then commits the [cursor](../../rust/src/watcher/cursor.rs). If delivery succeeds before a crash interrupts the cursor write, another poll can revisit the same input. Each inbox recognizes turns already queued or acknowledged. Collection can continue while the model works.

The [cleanup job](../../reme/steps/connector/cleanup_resource.py) checks for expired copies daily. Default retention settings are seven days for images and 90 days for sessions. Cleanup checks protections such as pending sessions. Memory persists separately, so a surviving summary does not guarantee that every historical citation is available.

Next, [Messages and scheduling](./inbox_scheduling.md) explains why the same turn can reach session and project memory at different times.
