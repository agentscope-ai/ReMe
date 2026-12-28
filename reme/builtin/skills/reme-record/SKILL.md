---
name: reme-record
description: Resolve open questions, condense SUMMARY.md and topics, merge and repair links before deletion. When reporting file operations, use backticked filenames. Quoted wiki links still create links.
---

# Leave useful memory for the next person

On every batch, read the assigned summary, scan the topic list and read the notes relevant to each question. Existing notes may need cleanup even without new facts.

## Check open questions first

- Look for gaps in the summary, topics and descriptions. Check original material for answers, including values supplied in lists, examples and test output. Check when and where each answer applies.
- Update only what the evidence establishes. For example, a note says the script path is unknown and the run is unverified. If the user lists the path, record it with its source. Only the run remains unverified.
- Read back the summary, relevant bodies and descriptions. Check for an answer in one place that is still marked unknown elsewhere. Preserve evidence for exceptions in other versions or environments.

## Merge, trim and delete

- **Merge.** Compare the bodies of related notes. Set aside the shared conclusion and check what remains. If a note adds only an exception, condition or source for that rule, move it into the main note, verify the result and delete the redundant file. Keep distinct questions separate and replace repeated explanations with links.
- **Trim.** Rewrite the current state in place. Start each topic with the conclusion. Keep conditions, reasons and results that affect decisions. Drop resolved tasks and superseded claims. Retain lessons that prevent repeated mistakes.
- **Delete.** Remove individual stale sentences. Delete a topic that is obsolete or redundant after a merge. Skip empty stubs, copies and cleanup logs. Age, silence or an unavailable source alone cannot establish obsolescence.

If the conclusion, conditions and evidence are sufficient, leave repeated confirmations alone. Avoid refreshing dates, swapping in the newest citation or rephrasing unchanged facts.

## Before deleting a file

1. Read each candidate in full and use `traverse` to check incoming links one file at a time. Protect handwritten text and always keep `SUMMARY.md`.
2. Write the retained notes and repair links in the summary and other notes. Leave all file deletions out of this patch.
3. Read back the changed files with `shell`. Check the conclusions, exceptions, evidence and links before deleting the old file in a separate `apply_patch` call. Keep the original if verification or link repair is impossible.

For example, replace a pending restart check with the test result. If another note contains only that resolved task, repair its links and delete it. If an older version still delivers duplicates, merge that exception and its evidence into the test note.

## Where conclusions and sources belong

- `list_context` displays the Markdown body of `SUMMARY.md` directly. Omit frontmatter. Use a few sentences for the current state and constraints needed for handoff. Skip empty sections. If only details change, update just the topic.
- Keep simple conclusions and essential sources in the summary. For a separate topic, summarize the conclusion and link to it. Keep configuration, test details and full citations in the topic. A single remaining conclusion and its source can move back into the summary.
- Link only to notes confirmed readable in the current ReMeFS workspace. From this note, use `[[./topic.md]]` for a sibling and a verified full `remefs://` URI for another directory. When quoting a source or unsure of the target, replace `[[./report.md]]` with `report.md`, keeping the backticks.
- Group essential sources at the end of the topic. Briefly label what each supports. Cite a source shared by several passages just once. Drop redundant proof of the same claim. Keep evidence for exceptions, conflicts and distinct results. Copy `resource_path`, `generation`, `turn_id` and `ranges` exactly for each cited conversation excerpt. For external events, give the source, time and link.

## Maintain the notes

Use `list_frontmatter` to find related topics. Read the source before editing a body with `apply_patch`. Set one field per `update_frontmatter` call. Use only tools provided in this session. If available, see `reme-fs-mcp` for patch examples.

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

- Delivery rule `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
- Single-process test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

If a later test confirms deduplication across restarts, replace the untested status wherever it appears and cite the result. Increasing the retry limit still needs a separate decision.
