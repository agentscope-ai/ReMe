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

Pass a complete patch in the `patch` argument to `apply_patch`. Match existing body text with context. Use `*** Add File` for new topics, `*** Move to` for renames and `*** Delete File` for deletions. This example assumes a new test confirmed deduplication across restarts. Substitute the actual evidence.

```text
*** Begin Patch
*** Update File: remefs://project/mailer/retry-checks.md
@@
-This may explain duplicate delivery. We still need the original request IDs to confirm the production cause. Persistence across restarts remains untested.
+This may explain duplicate delivery. We still need the original request IDs to confirm the production cause.
+
+A later test showed one delivery when reusing the same ID after a restart.
+`resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** End Patch
```

Omit YAML headers and delimiters. The assigned `SUMMARY.md` starts empty. Use `*** Update File`, `@@` and added lines for its first edit. Always edit it in place. If a multi-file patch fails midway, check what changed before finishing the remaining edits.

## Update a topic header

Set one field per `update_frontmatter` call. Arrays replace the previous value. On conflict, reread the latest content and merge.

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"description","value":"Reusing the same ID results in one delivery even across restarts."}
```

```json
{"path":"remefs://project/mailer/retry-checks.md","key":"memory_tags","value":["retry","deduplication","restart"]}
```

`SUMMARY.md` contains only Markdown. Never add frontmatter to it.
