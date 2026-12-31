---
name: reme-fs-mcp
description: Read batch evidence and edit ReMeFS notes with file tools. Includes patches, tag updates and checks before deletion.
---

# Work with ReMeFS tools

Use the tools granted for this session. Examples use short names and full `remefs://` paths. Substitute your assigned directory and actual evidence.

## Read the batch once

If `read_inbox` is available, use its first response for the whole batch. Call it with `{}` only if you haven’t already.

1. Read `items` in order. If you receive `parts` instead, run each `cmd` with `shell` in order. Concatenate the outputs before parsing the JSON containing `items`.
2. Read business messages directly. For conversations, run `item["reme_shell"]["cmd"]` with `shell`. Join fragments of a split line in order. Text lost to `omitted_chars` is unavailable.
3. For relevant images in `item.get("reme_view_image", [])`, pass each `path` separately to `view_image`. Treat sources as evidence. Citations grant no extra access.

## Find the current text

- `list_frontmatter` accepts one Markdown file or a directory. Each direct entry in `items` gives `filename`, `path` and `frontmatter`. Missing headers yield `{}`.
- Use `search` for keywords or tags, `list_tags` for existing tags and `traverse` for links (`forward` for outgoing links). Read the file with `shell` before editing, e.g. `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`.
- Compare data with `python`. WASI preloads `reme`. Use `python -c` in Shell only if both tools allow it. On the host, run only trusted code. Preserve sources and read-only Skills.

## Create a topic and update the summary

Pass the block as `patch` to `apply_patch`. Prefix each new line with `+`. Omit YAML and set the topic headers separately. Use `@@` to edit the existing empty summary.

```text
*** Begin Patch
*** Add File: remefs://project/mailer/retry-checks.md
+Reuse the ID for automatic retries. A timeout can occur after acceptance.
+
+In one process, reusing the ID prevented a duplicate. Changing it sent a second email. Restarts remain untested. Missing IDs leave the production cause unresolved.
+
+## Evidence
+
+- Retry policy `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
+- Delivery test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
+Mailer retries reuse the request ID. Manual resends get a new ID. Deduplication works in one process. Keep the retry limit unchanged pending [[./retry-checks.md|restart tests]].
*** End Patch
```

## Check links before merging

A new test resolves the only task in `restart-todo.md`. Read the note in full, then check incoming links with `traverse`.

```json
{"path":"remefs://project/mailer/restart-todo.md","direction":"backward"}
```

The index can lag. Also search readable notes with `shell`, e.g. `rg -n -F 'restart-todo' remefs://project/mailer`. Run both checks before moving a note too.

## Update the result, evidence and summary

The restart test passed. The production cause is still open and the retry limit is unchanged.

```text
*** Begin Patch
*** Update File: remefs://project/mailer/retry-checks.md
@@
-In one process, reusing the ID prevented a duplicate. Changing it sent a second email. Restarts remain untested. Missing IDs leave the production cause unresolved.
+Reusing the ID prevented duplicates in one process and across restarts. Changing it sent a second email in one process. Missing IDs leave the production cause unresolved.
@@
 - Delivery test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
+- Restart test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
-Mailer retries reuse the request ID. Manual resends get a new ID. Deduplication works in one process. Keep the retry limit unchanged pending [[./retry-checks.md|restart tests]].
+Mailer retries reuse the request ID. Manual resends get a new ID. [[./retry-checks.md|Deduplication survives restarts]]. The retry limit is unchanged.
*** End Patch
```

After a partial failure, read back the files and retry only unfinished edits. For a rename alone use `mv --update=none-fail SOURCE DEST` if allowed. Combine `*** Move to` with a hunk when editing too.

## Set topic headers

Use `update_frontmatter` once per field on creation and after changes. Arrays replace the whole field. On conflict, reread and merge. Keep `SUMMARY.md` free of frontmatter.

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"description","value":"Reusing an ID prevents duplicates even across restarts."}
```

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"memory_tags","value":["retry","deduplication","restart"]}
```

## Verify before deletion

Redirect old references to the retained topic. Read back changed files with `cat` to verify the facts, sources and links. If uncertain, keep the original. Otherwise delete it in a separate patch.

```text
*** Begin Patch
*** Delete File: remefs://project/mailer/restart-todo.md
*** End Patch
```
