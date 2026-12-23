---
name: reme-record
description: Consolidate SUMMARY.md and topic notes. Merge overlapping topics, trim long passages, delete obsolete material, preserve key evidence and repair links.
---

# Leave useful memory for the next person

Look for cleanup opportunities in the assigned directory on every batch, even without new facts. Scan the summary and topic list, then read relevant bodies. Would forgetting an item cause a wrong decision, a missed constraint or repeated work?

## Merge, trim and delete

- **Merge.** Look for existing topics first. Keep one topic per question. If another note repeats the main answer and adds only an exception or extra evidence, fold it into the main note. Keep separate topics for distinct questions. A single useful sentence can move back into the summary with its essential source.
- **Trim.** Revise the current state in place in both summaries and topics. Lead with the conclusion. Keep only reasons, conditions, results and open questions that affect decisions. Remove repetition, resolved tasks and superseded claims. Retain old lessons that explain a choice or prevent mistakes.
- **Delete.** Remove a stale sentence on its own. Delete an entire topic when it is obsolete or has no independent value after a merge. Skip empty stubs, historical copies and cleanup logs.

Check the original event time and scope. Distinguish plans, attempts, verified outcomes and inferences. One-off requests apply to their task alone. Preserve evidence for version differences and unresolved conflicts. Age, silence or an unavailable source alone cannot establish that a note is obsolete.

## Before deleting a file

1. Read each candidate in full and use `traverse` to check incoming links one file at a time. Protect handwritten text and always keep `SUMMARY.md`.
2. Write the retained notes and repair links in the summary and other notes. Leave all file deletions out of this patch.
3. Read back the changed files with `shell`. Check the conclusions, exceptions, evidence and links before deleting the old file in a separate `apply_patch` call. Keep the original if verification or link repair is impossible.

For example, replace a pending restart check with the test result. If another note contains only that resolved task, repair its links and delete it. If an older version still delivers duplicates, merge that exception and its evidence into the test note.

## Where conclusions and sources belong

- `SUMMARY.md` contains plain Markdown without frontmatter. `list_context` displays it directly. In a few sentences, give the current state, key constraints, open questions and agreed next step. Make it useful without following links. If only the details change, update just the topic.
- Keep simple conclusions and necessary sources in the summary. When a topic covers a conclusion, keep only the conclusion and a relative link in the summary. Move essential evidence into the topic and verify it there before removing repeated details and citations from the summary.
- Group essential sources at the end of the topic. Briefly label what each supports. Cite a source shared by several passages just once. Drop redundant proof of the same claim. Keep evidence for exceptions, conflicts and distinct results. Copy `resource_path`, `generation`, `turn_id` and `ranges` exactly for each cited conversation excerpt. For external events, give the source, time and link.

## Maintain the notes

Use the tools available in this session. See `reme-fs-mcp` for arguments and patch examples.

| Goal | Tools |
| --- | --- |
| Check evidence | `read_inbox` for this batch, `shell` for source text, `view_image` for images, `python` for comparisons |
| Find relevant topics | `list_frontmatter` for filenames, descriptions and tags, `search` for matches, `list_tags` for existing tags, `traverse` for links in both directions |
| Change files | `apply_patch` to edit bodies or add, rename and delete topics. `update_frontmatter` to set one topic field at a time |

The filename is the topic name. Omit `name`. Create the body first, then set `description` and `memory_tags` separately. Summarize the conclusion and its main limitation in one sentence. Reuse existing tags, up to three by default. Pass an array directly, e.g. `"value":["retry","deduplication"]`. Never quote the whole array.

## How a note grows

A single rule such as “Automatic retries reuse the request ID. An explicit resend gets a new ID.” can stay in the summary with its evidence. Once the team investigates timeouts and needs to look up test conditions, organize the same material as follows.

### `remefs://project/mailer/SUMMARY.md`

```markdown
Mailer reuses request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works in one process. Keep the retry limit unchanged until we test restarts. See [[./retry-checks.md|test conditions]].
```

### `remefs://project/mailer/retry-checks.md`

This shows the saved file. Omit the header when patching the body.

```markdown
---
description: Reusing the request ID prevents duplicate delivery in one process. Restarts remain untested.
memory_tags: [retry, deduplication]
---

Reuse the ID on automatic retries. Issue a new one for a deliberate resend. The server may have accepted the message before the client timed out.

In one process, reusing the ID delivered once. A new ID caused a second delivery. Restarts remain untested. Missing request IDs leave the production cause unresolved.

## Evidence

- Delivery rule `resource_path=remefs://resource/claude_code/c19.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
- Single-process test `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

If a later test confirms deduplication across restarts, replace the untested status wherever it appears and cite the result. Increasing the retry limit still needs a separate decision.
