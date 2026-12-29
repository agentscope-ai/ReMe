---
name: reme-record
description: Update summaries and topic notes from new evidence. Resolve open questions, merge duplicates and check links before removing obsolete notes.
---

# Update memory from evidence

If the full `read_inbox` batch only asks about or repeats existing memory, including old questions or advice, stop. Call no more tools and leave empty summaries empty. In mixed batches, record only new evidence.

## Decide what changed

Read `SUMMARY.md` in the assigned directory. Use `list_frontmatter` to find relevant topics, then read their bodies.

- Check open questions against the original messages, lists and test output. A user supplying a missing script path resolves the location. Record the path and source, leaving the outcome unverified.
- Replace outdated claims in the assigned directory. Keep conditions and exceptions that affect decisions, including conflicting results across versions or environments.
- When the conclusion and evidence still hold, skip cosmetic rewrites, date changes and duplicate citations.

## Choose where to write

- **Summary.** `list_context` shows the body of `SUMMARY.md`. Keep it short and free of frontmatter. A simple decision can live here with its source. For a detailed topic, give the conclusion, key constraint and a link. Keep the evidence in the topic.
- **Topic.** The filename supplies the title. Omit `name`. Start with the answer, then give conditions, results and unresolved questions. If only details change, update just the topic.
- **Evidence.** Group sources at the end, each labeled with what it proves. Cite each once. Copy `resource_path`, `generation`, `turn_id` and `ranges` exactly from conversation items. For external events include source, time and URL.

Link verified notes with `[[./topic.md]]` locally or a full `remefs://` URI across directories. Wiki links inside quotes still count as links. When reporting a file operation or an unverified target, use only a backticked filename such as `report.md`.

Use `apply_patch` for bodies. For each new topic, set `description` and `memory_tags` in separate `update_frontmatter` calls. Describe the conclusion and its main limitation in one sentence. Pass tags as a JSON array. Prefer one to three existing tags. The default index allows 20 distinct tags per file after normalization. See `reme-fs-mcp` for examples.

## Merge without losing evidence

If two topics answer the same question, move distinct conditions, exceptions and sources into one. For independent questions, link the shared conclusion. Remove stale sentences in place. Age, silence or an inaccessible source alone cannot justify deletion.

1. Protect user-written originals and `SUMMARY.md`. Read each candidate in full. Check incoming links with `traverse` and search current files with `shell` in case the index lags.
2. Save the retained material and repair links first. Read back the summary, descriptions and bodies. Resolve any mismatch between a new answer and a stale open question.
3. Delete a redundant topic in a separate `apply_patch` only after verifying the evidence and links. If you cannot verify or repair them, keep the file.

## Example after a retry test

### `remefs://project/mailer/SUMMARY.md`

```markdown
Mailer retries reuse the request ID. Manual resends get a new ID. Deduplication works in one process. Keep the retry limit unchanged pending [[./retry-checks.md|restart tests]].
```

### `remefs://project/mailer/retry-checks.md`

```markdown
---
description: Reusing an ID prevents duplicates in one process, with restarts still untested.
memory_tags: [retry, deduplication]
---

Reuse the ID for automatic retries. A timeout can occur after acceptance.

In one process, reusing the ID prevented a duplicate. Changing it sent a second email. Restarts remain untested. Missing IDs leave the production cause unresolved.

## Evidence

- Retry policy `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
- Delivery test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```
