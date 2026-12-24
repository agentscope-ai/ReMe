# Data collection

The collector tracks two positions. A **byte offset in the client log** tells it where to resume. **Line numbers in the workspace copy** let agents find the original messages.

![The collector saves a source cursor and each agent acknowledges its own inputs](../figure/reme5/pipeline.svg)

## Where reading starts

The [default preset](../../reme/builtin/config/default.yaml) checks approved logs on startup and every minute. The first scan starts at the end of existing files (`start_at=end`). A restart resumes at a valid saved cursor. See [importing history](./connector.md#history) for older logs.

The [watcher](../../reme/components/connector/harness/base.py) passes the configured local directory to Rust. The [scanner](../../rust/src/watcher/scanner.rs) detects changes and the [JSONL reader](../../rust/src/watcher/jsonl.rs) returns complete records. A partially written line waits for the remaining bytes.

## A log line and a completed turn

Logs can contain user input, progress reports, tool events and final answers. Each connector interprets its own events before passing messages to a [shared journal](../../reme/components/connector/harness/journal.py).

| Source | Completion signal | Avoiding premature delivery |
| --- | --- | --- |
| [Codex](../../reme/components/connector/harness/codex.py) | Final responses and task completion events | An asynchronous question marked `final_answer` still counts as commentary |
| [Claude Code](../../reme/components/connector/harness/claude_code.py) | An assistant reply with stop reason `end_turn` | Intermediate replies remain progress messages |

The journal delivers a reference to a complete turn only after a final answer appears. A growing log alone does not mean a turn is ready.

## What the workspace keeps

| Relative path | Purpose |
| --- | --- |
| `resource/codex/s42.jsonl` | Normalized messages, one per line |
| `resource/codex/s42.session.json` | Source identity, generation and validation data |
| `resource/codex/s42.cursor.json` | Committed source position for the next poll |

`ranges=[[8,10]]` identifies lines 8 through 10 in the copy. A turn can span multiple ranges. [References](../../reme/schema/context.py) also carry `generation` because the same lines can mean something else after file replacement.

Copies are redacted and length-limited. For omissions, check key details against the authorized original log. Images are stored separately in `resource/images/`.

## Recovery after an interruption

The [collector](../../reme/components/connector/harness/journal.py) saves messages, delivers references and then commits the cursor without waiting for the model. If it restarts between delivery and commit, the inbox recognizes replayed references.

When a copy expires, saved notes can outlive the source they cite. See the [cleanup job](../../reme/steps/connector/cleanup_resource.py) and [retention periods](./connector.md#retention).

Next, [Messages and scheduling](./inbox_scheduling.md) explains why the same turn can reach session and project memory at different times.
