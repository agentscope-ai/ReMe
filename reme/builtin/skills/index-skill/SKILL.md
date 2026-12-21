---
name: index-skill
description: Choose reusable tags and verify relative Markdown links when updating ReMe session, topic or project records.
---

# Maintain tags and links

Tags group related records. A link tells the reader where to find supporting evidence, a reproduction or a later result.

## 1. Choose tags for each file

Read the body and its header tag array (default field `memory_tags`). Look up existing tags in the current target directory. Replace the example path with that directory.

```text
reme_list_tags(path="remefs://auto_memory/codex/abc", order_by="file_count")
```

- Each entry in `items` is a `[tag, file count]` pair. To check how a tag is used, pass its name in the `tags` array of `reme_search` with the same `path`.
- Keep relevant tags and reuse existing terms. Use `shell` and `redirection` for a redirect failure. A passing mention of `grep` needs no tag.
- Tag the overview for the whole record and each detail file for its own topic. Deduplicate. The defaults allow up to 3 tags per file and 64 characters per tag. Follow the configured limits.

## 2. Check a link before adding it

Search for a distinctive phrase within the target directory. Use `grep` for recent edits while the index catches up. Open the candidate and verify the conditions and conclusion.

```text
reme_search(query="redirection", path="remefs://auto_memory/codex/abc")
reme_shell(cmd="grep -rn redirection remefs://auto_memory/codex/abc")
reme_shell(cmd="cat remefs://auto_memory/codex/abc/verification.md")
```

In a detail file, explain what the reader will find.

```markdown
Redirection failed only in the read-only directory. See the [permission tests](./verification.md).
```

Use full `remefs://` URIs in tool arguments and patch headers. Use relative Markdown links to accessible files. Reuse existing links and repair them after a move or merge. Keep an index-only overview to one link per detail file. Put explanations in the details.

## 3. Save and verify

- Edit links with `reme_apply_patch(patch=patch)`. Preserve handwritten text and sources.
- For tags, pass a complete JSON array. Never quote the array as a string. Reread and merge on conflict.

```text
reme_update_frontmatter(path=p, key="memory_tags", value=["shell", "redirection"])
```

Read back the file and follow changed links. Update the overview's `description` only if missing or stale. After indexing, use `reme_search(tags=["redirection"])` to find tagged files. Check link targets with `reme_traverse(path=p, direction="forward")`. Before moving or merging a note, use `reme_traverse(path=p, direction="backward")` to find links that need updating. Arrows always point from the citing note to the target. An index delay alone is no reason to repeat a write.
