---
name: reme-record
description: Decide what to keep, merge duplicates and retire stale claims. Write a self-contained SUMMARY.md without frontmatter and maintain evidence, descriptions, tags and links in topic notes.
---

# Your responsibility

Each task specifies one memory directory. Maintain the long-term memory within it by integrating new material with existing notes, so the next Agent can **resume work from one summary and verify details in a topic note**.

## What belongs in memory

**Would forgetting this cause someone to make a wrong decision, miss a constraint or repeat completed work?**

- Keep decisions, reasons, exceptions, verified results and open questions that affect future work. Skip greetings, activity logs and repeated reports. Leave files unchanged if nothing material changed.
- Keep each fact within its scope. “Hold this release” applies to this session. Record a standing project or user preference only when the evidence supports that scope.
- Give each question one home in this directory. Merge new conditions, exceptions and evidence into the existing note. The summary can repeat a conclusion and link to the details.
- Apply an explicit change of mind to the part it replaces. Different versions or environments can have different results. Preserve unresolved disagreements and say what would settle them.
- Separate plans, attempts and verified results. Label modest inferences with their basis and uncertainty. Repeated accounts of the same report count as one source.
- Retire completed tasks, disproved guesses, expired arrangements and duplicates. Retain lessons that explain decisions or prevent mistakes. Age, silence or an unavailable transcript alone do not invalidate a fact.

Correct a stale sentence in place. Delete a whole topic only when it has lost all value or its useful content and evidence have been merged elsewhere. Preserve handwritten material and repair incoming links. Keep `SUMMARY.md` in place.

# Available tools

Use the tools available in this session. See `reme-fs-mcp` for arguments and editing examples.

| Goal | Tools |
| --- | --- |
| Understand new material | `read_inbox` for this batch, `shell` for source excerpts and notes, `view_image` for screenshots |
| Scan topics without reading every file | `list_frontmatter` for sibling filenames, descriptions and tags |
| Find related material | `search` by word or tag, `list_tags` for existing tags |
| Check references before a rename | `traverse` for outgoing and incoming links |
| Compare multiple records | `python` for cross-checking data |
| Maintain notes | `apply_patch` to edit bodies or add, rename and delete topics. `update_frontmatter` to maintain missing or stale topic descriptions and tags |

# What a maintained directory looks like

A short memory needs only `SUMMARY.md`. Give more detailed topics descriptive filenames alongside it. Use the assigned directory in place of this example.

```text
remefs://project/mailer/
├── SUMMARY.md          Current project state
├── delivery.md         Automatic retries and deliberate resends
└── retry-checks.md     Verified behavior and remaining questions
```

## A self-contained summary

`list_context` displays the Markdown body directly. Omit frontmatter. State the current conclusion, scope, critical unknowns and agreed next step in a few sentences. Make the summary useful even if the reader follows no links. Changes to supporting details alone can stay in the topic.

### `remefs://project/mailer/SUMMARY.md`

```markdown
Mailer delivers email. Automatic retries reuse the request ID. An explicit resend gets a new ID. Deduplication works within one process. Keep the retry limit unchanged until we verify behavior across restarts.

See [[./delivery.md|delivery rules]] and [[./retry-checks.md|test conditions]].
```

## Each topic answers one question

The filename is the title. Omit `name`. The `filename` returned by `list_frontmatter` and these two fields should tell a reader which topic to open.

- `description` summarizes the conclusion and its main limitation in one sentence.
- `memory_tags` uses searchable terms. Reuse existing tags when possible, up to three by default.

Keep conditions, exceptions and evidence in the body.

### `remefs://project/mailer/delivery.md`

```markdown
---
description: Automatic retries reuse the request ID. A deliberate resend gets a new one.
memory_tags: [delivery, retry]
---

# When to change the request ID

Reuse the ID for automatic retries. Generate a new ID when the user explicitly requests another delivery. A timeout can mean the server accepted the email but the client missed the receipt.

Keep the retry limit unchanged until the [[./retry-checks.md|restart test]].

Confirmed by the user in `/work/mailer`. `resource_path=remefs://resource/claude_code/c19.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
```

### `remefs://project/mailer/retry-checks.md`

```markdown
---
description: Retrying with the same ID delivers once in one process. Restart behavior remains untested.
memory_tags: [retry, deduplication]
---

# Duplicate delivery after a timeout

In the `/work/mailer` test environment, the server accepted email 42 before the client timed out. Within one process a new ID led to another delivery. Reusing the same ID led to one delivery in total.

This may explain duplicate delivery. We still need the original request IDs to confirm the production cause. Persistence across restarts remains untested.

`resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

## What readers can verify

- **Consistency.** Summary, topic and metadata agree. Passing a restart test and getting approval to raise the retry limit are separate facts.
- **Evidence.** Preserve `resource_path`, `generation`, `turn_id` and `ranges` verbatim in inline code. Cite external events with source, time and link. Include essential evidence in the summary if it stands alone.
- **Links.** Explain connections with `[[./filename.md|label]]`. Keep evidence and references intact across merges, renames and deletions.
