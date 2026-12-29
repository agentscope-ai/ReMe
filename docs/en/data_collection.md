# Data collection

Where should the next scan resume? Where can the agent cite a message? When [checking a captured turn](./connector.md#check), distinguish these positions.

| Position | JSONL sources | SQLite sources |
| --- | --- | --- |
| Source cursor | Byte offset in a Codex or Claude Code log | Per-session record position in OpenClaw or Hermes |
| Evidence in the workspace | Lines in the `messages.jsonl` copy | Lines in the same format after conversion |

The diagram follows a JSONL source. Each [inbox](./inbox_scheduling.md) tracks its own processing after delivery. [Screen captures](#screen-capture) are stored separately.

![The collector saves a source cursor and each agent acknowledges its own inputs](../figure/reme5/pipeline.svg)

## Where reading starts

The [default preset](../../reme/builtin/config/default.yaml) checks approved logs on startup and every minute. The first scan starts at the end of existing files (`start_at=end`). A restart resumes at a valid saved cursor. See [importing history](./connector.md#history) for older logs.

The [JSONL watcher](../../reme/plugins/context/components/connector/harness/base_jsonl.py) passes the configured local directory to Rust. The [scanner](../../engine/src/watcher/scanner.rs) detects changes and the [JSONL reader](../../engine/src/watcher/jsonl.rs) returns complete records. A partially written line waits for the remaining bytes.

If a log changes during the first scan, ReMe checks the saved cutoff before accepting new messages. A shortened or reformatted file that no longer matches pauses that file alone. Restore the original log at the same path and keep the saved cursor so the next scan can resume.

The [SQLite watcher](../../reme/plugins/context/components/connector/harness/base_sqlite.py) reads committed rows per session using OpenClaw’s `transcript_events.seq` or Hermes’s `messages.id`. Starting at the end saves the initial boundary for each session. If a user asks a question before startup and the assistant answers later, the inbox receives both messages.

After a database replacement or truncation, ReMe checks the identities of the last eight user and assistant messages. A new message can reuse a sequence number and timestamp. Its ID distinguishes it from the skipped turn. If a shorter copy temporarily hides the end of the same history, ReMe keeps the original cutoff. Large initial checkpoints are stored in pages and published together. If ReMe cannot verify where the shared history ends, it pauses that session to keep older turns out of the inbox.

Deleting a complete turn leaves later unchanged turns behind the same cutoff. If a reply disappears while its question remains, ReMe pauses the session to avoid pairing that question with a new answer. It also pauses when a rewrite mixes old and new messages or a visible message reuses an ID from the saved initial tail.

Changing a Hermes session's working directory affects new turns. Messages already collected keep their identity. If you retract an unanswered question in Hermes, the next reply cannot be attributed to that question.

When Hermes compacts a session and carries a message forward with the same UID, role, timestamp and content, the watcher reads it at its original position. Completed history stays excluded, and an open question can still receive a later answer.

### What happens when a record is damaged?

Once ReMe knows which session owns a log, it checks each event for malformed JSON, invalid Unicode, non-finite numbers and invalid database field types. A damaged event breaks the current turn. When more data follows, the watcher skips the damaged record and clears open questions and partial replies. The next full question and answer can enter the inbox. The original log stays intact. A warning reports the session, the number of skipped records in that batch and the first affected position. For JSONL this is the byte offset just after the line. For SQLite it is the row sequence or ID.

When the last event is malformed, the watcher saves progress up to that event and retries it on the next poll. Repairing the event in place lets the watcher retry the original turn. Once the cursor has advanced past a gap, a restart does not backfill that turn. A partial JSONL line still waits for a newline. An unreadable session header, an [oversized record](./connector.md#recovery), conflicting history or a failed write pauses collection from the affected source. Other sessions can continue even if the collection Job reports a failure.

An unreadable session cursor stays in place. If a queued transcript, its metadata or the attachment directory is temporarily unreadable, the inbox keeps that session pending while agents read other sessions. Restore the original files and let the watcher verify the transcript before retrying.

## A log line and a completed turn

Logs can contain user input, progress reports, tool events and final answers. Each connector interprets its own events before passing messages to a [shared journal](../../reme/plugins/context/components/connector/harness/journal.py).

| Source | Completion signal | Avoiding premature delivery |
| --- | --- | --- |
| [Codex](../../reme/plugins/context/components/connector/harness/codex.py) | Final responses and task completion events | An asynchronous question marked `final_answer` still counts as commentary |
| [Claude Code](../../reme/plugins/context/components/connector/harness/claude_code.py) | An assistant reply with stop reason `end_turn` | Intermediate replies remain progress messages |
| [OpenClaw](../../reme/plugins/context/components/connector/harness/openclaw.py) | Assistant `stopReason` is `stop` with no tool call | Skip side entries and internal input. Text alongside `toolCall`, `toolUse` or `functionCall` is progress |
| [Hermes](../../reme/plugins/context/components/connector/harness/hermes.py) | Normal or omitted finish reason with no tool calls | Read message bodies only for visible users and assistants. Skip subagents and scheduled tasks |

Claude Code marks local commands and task notifications in the log. The connector checks these markers so a message quoting a command still counts as user input.

Suppose you send a picture, the assistant says “Checking” and calls a tool, then you add “Only check the right side.” The inbox receives one reference when the final answer arrives. It covers the picture, progress update, follow-up and answer. Tool results and hidden reasoning stay out of the copy.

## What the workspace keeps

| Relative path | Purpose |
| --- | --- |
| `resource/codex/s42/messages.jsonl` | Normalized messages, one per line |
| `resource/codex/s42/images/` | Images belonging to session `s42` |
| `resource/codex/s42/meta.json` | Source identity, generation and validation data |
| `resource/codex/s42/cursor.json` | Committed source position for the next poll |

`ranges=[[8,10]]` identifies lines 8 through 10 in the copy. A turn can span multiple ranges. [References](../../reme/plugins/context/schema/session.py) also carry `generation` because the same lines can mean something else after file replacement.

Copies are redacted and length-limited. For omissions, check key details against the authorized original log. Text and images keep their original order. ReMe stores each validated inline image once per session. Different sessions keep independent copies so cleanup in one session leaves others intact. External image URLs, local image paths, audio, video and documents leave a `missing: true` placeholder. The watcher never opens these URLs or paths. When Hermes has already replaced an image with `[screenshot]` in its database, ReMe preserves that marker.

## Recovery after an interruption

The [collector](../../reme/plugins/context/components/connector/harness/journal.py) saves messages, delivers references and then commits the cursor without waiting for the model. If it restarts between delivery and commit, the inbox recognizes replayed references.

When a copy expires, saved notes can outlive the source they cite. See the [cleanup job](../../reme/plugins/context/steps/cleanup_resource.py) and [retention periods](./connector.md#retention).

Next, [Messages and scheduling](./inbox_scheduling.md) explains why the same turn can reach session and project memory at different times.

## Screenshot storage and deduplication {#screen-capture}

Screen capture is off by default. Once [enabled](./configuration.md#screen-capture), the [collector](../../reme/plugins/context/components/connector/screenshot.py) checks each display every five minutes. It saves all displays on the first pass, then only changed screens. For example, if only your left display changes, the right display produces no new file.

ReMe verifies the stored bytes before reusing a screenshot and recreates a missing copy. If the path contains different data or has become a directory, capture reports an error and leaves it untouched.

ReMe stores screenshots under `remefs://resource/screenshots/`. Each PNG takes its name from the SHA-256 hash of its contents, so identical images share a file. The collector saves the last hash for each display in `cursor.json` to resume comparisons after a restart.

ReMe checks that the images and checkpoint updates fit the write limits before saving any PNG. If capture stops after writing a file, the next run can retry the sample and cleanup can still remove the file when it expires.

**Screenshots preserve the full display and may contain sensitive information.** The [collection step](../../reme/plugins/context/steps/collection.py) does not deliver screenshots to Context Agent inboxes. The [snapshot store](../../reme/plugins/context/components/resource_store/snapshot.py) updates the last observation time even when the screen is unchanged. By default, the next [scheduled cleanup](./configuration.md#retention) removes screenshots that the collector created and has not seen for three days. Reusing an identical, pre-existing file leaves it outside cleanup.
