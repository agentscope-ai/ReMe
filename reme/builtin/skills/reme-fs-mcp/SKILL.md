---
name: reme-fs-mcp
description: Look up tool arguments and examples. Check sources and images, follow tags and links, browse topics with list_frontmatter, edit bodies with apply_patch and change topic headers with update_frontmatter.
---

# Inspect and edit ReMeFS files

Use the tools available in this session. Examples use short tool names, full `remefs://` paths for files and relative links in notes. Substitute your assigned directory.

## Check the evidence

- If this batch exposes `read_inbox`, call it with `{}`. Read business messages from `items`. A conversation turn can span several items. Pass each `item["reme_shell"]` unchanged to Shell. Use `item.get("reme_view_image", [])` to find related images and pass each relevant `path` to `view_image`. Use only the supplied ranges. Citations in existing notes grant no additional access. Omitted text cannot be recovered.
- Read files with `shell`, for example `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`. Use `python` to compare datasets. If Shell permits Python and the Python Job is enabled, `cmd` accepts `python -c` and `python3 -c`. The WASI sandbox preloads `reme`. If host execution is enabled instead, only run trusted code. Sources and skills are read-only. Edit the summary in place with `apply_patch`.
- Give `list_frontmatter` a file or directory, for example `{"path":"remefs://project/mailer"}`. A directory lists direct children only. Results contain `filename`, `path` and `frontmatter` without the body. An absent header returns `{}`.
- Use `search` for words or tags and `list_tags` for current tags. Use `traverse` with `forward` for outgoing links or `backward` for incoming references. Read files directly if recent edits have yet to appear in the index.

## Edit bodies

Pass a complete patch in the `patch` argument to `apply_patch`. These examples show creation and editing. Substitute the assigned directory, actual text and original sources. Omit YAML headers and delimiters.

Create a topic with `*** Add File`. Prefix each body line with one `+` and omit `@@`. Fill the empty summary created by the system with `*** Update File` and `@@`.

```text
*** Begin Patch
*** Add File: remefs://project/mailer/retry-checks.md
+Reuse the ID on automatic retries. Issue a new one for a deliberate resend. The server may have accepted the message before the client timed out.
+
+In one process, reusing the ID delivered once. A new ID caused a second delivery. Restarts remain untested. Missing request IDs leave the production cause unresolved.
+
+## Evidence
+
+- Delivery rule `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
+- Single-process test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
+Mailer reuses request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works in one process. Keep the retry limit unchanged until we test restarts. See [[./retry-checks.md|test conditions]].
*** End Patch
```

A new test confirms deduplication across restarts. Replace the pending check in the topic and summary. Keep the production cause open and preserve the retry limit. Then update the header as shown below.

```text
*** Begin Patch
*** Update File: remefs://project/mailer/retry-checks.md
@@
-In one process, reusing the ID delivered once. A new ID caused a second delivery. Restarts remain untested. Missing request IDs leave the production cause unresolved.
+Reusing the ID delivered once both within one process and across restarts. A new ID caused a second delivery within one process. Missing request IDs leave the production cause unresolved.
@@
 - Single-process test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
+- Restart test `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
-Mailer reuses request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works in one process. Keep the retry limit unchanged until we test restarts. See [[./retry-checks.md|test conditions]].
+Mailer reuses request IDs for automatic retries. An explicit resend gets a new ID. Deduplication works across restarts. The retry limit is unchanged. See [[./retry-checks.md|test conditions]].
*** End Patch
```

For a rename alone, use `mv --update=none-fail SOURCE DEST` if Shell allows it. Use `*** Move to` with an edit hunk. If a multi-file patch fails midway, check which changes took effect before completing the rest.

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
