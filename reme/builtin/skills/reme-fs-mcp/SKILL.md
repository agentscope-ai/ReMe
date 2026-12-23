---
name: reme-fs-mcp
description: Look up tool arguments and examples. Check sources and images, follow tags and links, browse topics with list_frontmatter, edit bodies with apply_patch and change topic headers with update_frontmatter.
---

# Inspect and edit ReMeFS files

Use the tools available in this session. Examples use short tool names, full `remefs://` paths for files and relative links in notes. Substitute your assigned directory.

## Check the evidence

- Call `read_inbox` with `{}`. Read business messages from `items`. A conversation turn can span several items. Pass each `item["reme_shell"]` unchanged to Shell. Use `item.get("reme_view_image", [])` to find related images and pass each relevant `path` to `view_image`. Omitted text cannot be recovered.
- Read files with `shell`, for example `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`. Use `python` to compare datasets. Sources and skills are read-only.
- Give `list_frontmatter` a file or directory, for example `{"path":"remefs://project/mailer"}`. A directory lists direct children only. Results contain `filename`, `path` and `frontmatter` without the body. An absent header returns `{}`.
- Use `search` for words or tags and `list_tags` for current tags. Use `traverse` with `forward` for outgoing links or `backward` for incoming references. Read files directly if recent edits have yet to appear in the index.

## Edit bodies

Pass a complete patch in the `patch` argument to `apply_patch`. These examples show creation and editing. Substitute the assigned directory, actual text and original sources. Omit YAML headers and delimiters.

For a new topic, follow `*** Add File` directly with body lines. Prefix every line with `+`. Omit `@@`.

```text
*** Begin Patch
*** Add File: remefs://project/mailer/retry-checks.md
+In one process, reusing the ID delivered once. A new ID caused a second delivery. Restarts remain untested. Missing request IDs leave the production cause unresolved.
+
+## Evidence
+
+- Single-process test `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** End Patch
```

For an existing file, use `*** Update File` and `@@`. If a test confirms deduplication across restarts, revise the old conclusion and keep the remaining limitations and evidence.

```text
*** Begin Patch
*** Update File: remefs://project/mailer/retry-checks.md
@@
-In one process, reusing the ID delivered once. A new ID caused a second delivery. Restarts remain untested. Missing request IDs leave the production cause unresolved.
+Reusing the ID delivered once both within one process and across restarts. A new ID caused a second delivery within one process. Missing request IDs leave the production cause unresolved.
@@
 - Single-process test `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
+- Restart test `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** End Patch
```

The system creates `SUMMARY.md`. Even when empty, edit it in place with `*** Update File`, `@@` and added lines. Use `*** Move to` to rename a topic. If a multi-file patch fails midway, check which changes took effect before completing the rest.

## Delete a merged or obsolete topic

Suppose `restart-todo.md` contains only the check completed above. Read the note, then use `traverse` to find incoming links. Check one file per call. Never encode a list of paths as a string.

```json
{"path":"remefs://project/mailer/restart-todo.md","direction":"backward"}
```

Redirect links to the retained topic. Use `cat` in `shell` to read back the changed files and check the result, evidence and links. Then delete the old file in a separate `apply_patch` call.

```text
*** Begin Patch
*** Delete File: remefs://project/mailer/restart-todo.md
*** End Patch
```

## Update a topic header

Set one field per `update_frontmatter` call. Arrays replace the previous value. On conflict, reread the latest content and merge.

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"description","value":"Reusing the same ID results in one delivery even across restarts."}
```

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"memory_tags","value":["retry","deduplication","restart"]}
```

`SUMMARY.md` contains only Markdown. Never add frontmatter to it.
