# Capture sessions

Chat normally in Codex or Claude Code. The client writes local logs. ReMe reads new entries and hands completed turns to background agents. **Capture works without installing a Skill in your chat client.** To let that client look up notes too, see [Connect your agent](./quick_start_agent.md).

## Choose the log directories {#start}

[Configure the model](./quick_start_context.md#model) that will organize conversations. **Conversations in the selected directories may be sent to that model.** For manual notes and queries alone, use `reme start config=file_system`.

By default ReMe watches both locations below. Logs must be readable on the service host. For remote development, check which machine actually stores them.

| Client | Default root | Files relative to root | Environment variable |
| --- | --- | --- | --- |
| Codex | `~/.codex/sessions` | `*/*/*/rollout-*.jsonl` | `REME_CODEX_SESSIONS` |
| Claude Code | `~/.claude/projects` | `*/*.jsonl` | `REME_CLAUDE_PROJECTS` |

Choose one startup command in terminal one. These examples use the default model backend. For AgentScope or Claude Code, add the corresponding `config` from the [startup guide](./quick_start_context.md#start).

::: code-group

```bash [Default directories]
reme start
```

```bash [Custom directories]
reme start \
  components.connector.local_codex.root=/data/codex/sessions \
  components.connector.local_claude.root=/data/claude/projects
```

:::

Point at the root in the table. For `/data/codex/sessions/2026/06/01/rollout-demo.jsonl`, stop at `sessions`. Changing one root leaves the other on its environment setting or default. To collect only one source, point the other at a dedicated empty directory. CLI values override environment variables.

## Finish a turn and check three stages {#check}

Wait for startup, then chat in your client. For example, “Email 42 arrived, but the client timed out. What two things should we verify before retrying?” Wait for the final reply. The default service checks logs every minute. Processing and indexing take additional time.

Run these in terminal two. For Claude Code, replace `codex` in the first command with `claude_code`.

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

The first scan starts at the end of existing logs (`start_at=end`). Restarts reuse valid saved positions. To process approved history from the beginning, use a fresh workspace and a separate directory containing just those logs, with the nesting shown above.

For a Codex history import, save this as `history.yaml` and replace both paths, pointing the second at an empty directory. Try a small sample first. Larger imports may require more model calls.

```yaml
extends: default
components:
  connector:
    local_codex:
      root: /data/approved/sessions
      start_at: beginning
    local_claude:
      root: /data/empty
```

Stop any service using the same port before running this. For Claude Code, move `start_at: beginning` under `local_claude` and use its projects root, leaving the Codex root empty.

```bash
reme start config=history.yaml workspace_dir=./history-workspace
```

## How long are copies kept?

Client logs stay in place. ReMe saves processed `<session_id>.jsonl` files under `remefs://resource/codex/` or `remefs://resource/claude_code/`. The adjacent `.session.json` tracks the source version and `.cursor.json` records read progress. By default, messages keep up to 1,000 text characters, preserving both ends of long messages. Redaction can miss sensitive details. Review the selected directories first.

The [default configuration](../../reme/builtin/config/default.yaml) runs [cleanup](../../reme/steps/connector/cleanup_resource.py) daily at 03:00. Images under `resource/images/` default to seven days and session copies to 90 days. Pending work can defer cleanup. Notes live separately, so cited sources can expire while summaries remain.

See [Data collection](./data_collection.md) for turn detection or [Harness Connector](./plugins/harness_connector.md) to support another log format.
