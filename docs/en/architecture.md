# Design and architecture

A memory should be easy to inspect, correct and hand to another agent. ReMe gives each note a path. An agent with access to the same workspace can open it after a change of model, terminal or session.

![ReMe architecture with conversation processing, file tools, a shared file system and storage backends](../figure/reme-overview-animated.svg)

## Memory as File, File as Memory

**Memory as File.** Put a decision, its assumptions, evidence and next action in Markdown. Store a short `description` and reusable `memory_tags` in YAML frontmatter. Here is one possible `remefs://project/mailer/retry.md`.

```markdown
---
description: Verify deduplication before changing the retry policy
memory_tags: [mail, retry]
---

The server accepted message 42 before the client timed out.
Replay the same ID and count deliveries.
[Tuesday's observation](tue.md)
```

**File as Memory.** Existing Markdown under an indexed root is searchable too. The keyword index ranks passages, the tag index groups notes by their metadata, and the link graph follows relative links to evidence. Indexes refresh asynchronously. Read the file directly to check an edit immediately.

## Follow a request

Consider `reme shell cmd="cat remefs://project/mailer/tue.md"`.

1. The CLI calls the running service. HTTP uses `/shell` and MCP exposes `reme_shell`. Service configuration controls which clients can see the job.
2. The `shell` job in `file_system.yaml` selects `fs_shell_step`. The step resolves paths and intersects configured operations and directories with the request scope.
3. The file system enforces access. Storage performs I/O. The Rust engine processes authorized content. Each shell call starts at the workspace root.
4. The agent receives a result. To loop, deduplicate or summarize across files, switch to [Python CodeAct](./python.md). Its preloaded `reme` object accesses the same workspace.

[Files and permissions](./file_system.md) · [Service interfaces](./integration.md#http-api) · [Command reference](./reference/jobs.md)

## From conversation logs to context queries

![Session capture and direct note editing both lead to the same file workspace](../figure/reme5/layers.svg)

| Record | Origin | How to check it |
| --- | --- | --- |
| Original log | Codex or Claude Code on the source machine | Check authorized roots and collection start position |
| Captured messages | A watcher saves processed messages under `resource/` | Read the cited ranges at the specified generation |
| Memory overview | A Context Agent reads inbox references and maintains `OVERVIEW.md` | Use `list_context` to find an `origin_path`, then open it |
| Ordinary note | A person or agent writes Markdown | Open the path or find a keyword with `search` |
| Index | Derived from files in scope | Check refresh and permissions if results differ from the source |

One completed turn can reach several independent inboxes. `auto_memory` works within a session. `auto-project` maps working directories to shared project decisions. `auto-dream` evaluates longer-lived preferences. Each processes its own task and acknowledges its own batches. A finding can remain in just one of the [three scopes](./memory.md).

## What needs to survive

- Preserve the workspace and any separate storage backend in a [backup](./deployment.md). Indexes can be rebuilt. Original notes, captured messages, task overrides and unread state need to be saved.
- A line number refers to a particular version. When verifying a decision, check that the source is still readable and the version still matches. Revisit a conclusion when the underlying evidence changes.
- A [reminder](./reminder.md) records an event that merits attention. A personal assistant decides how to deliver it. Reading an inbox, delivering a notification and receiving a user acknowledgement are different events.

Next, [work with project notes](./quick_start.md) or [configure shared context](./context.md).
