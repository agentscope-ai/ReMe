# Collect new sessions

First [choose approved log directories](./configuration.md). File operations alone need no session collection.

| Connector | Environment variable | Log pattern |
| --- | --- | --- |
| Codex | REME_CODEX_SESSIONS | `*/*/*/rollout-*.jsonl` |
| Claude Code | REME_CLAUDE_PROJECTS | `*/*.jsonl` |

## Why is the first batch empty?

New watchers start at the end by default. Complete a new turn in an approved directory after startup. Allow a polling interval and inspect `reme manage_agent action=list`. To replay a sanitized sample from the beginning, use a fresh workspace and this configuration.

```yaml
extends: default
components:
  connector:
    local_codex:
      start_at: beginning
```

Each source persists its read position. Parsing, redaction and length limits shape the stored resource records. Inboxes track pending batches separately from collection progress so failed model work can be retried. Review which sources are safe to share before relying on redaction.

## Another collection example

`connector.yaml` extends `file_system` and leaves screen capture disabled. Only consider enabling it with explicit permission to capture and store the displayed content. For another session format, see [Harness Connector](./plugins/harness_connector.md).
