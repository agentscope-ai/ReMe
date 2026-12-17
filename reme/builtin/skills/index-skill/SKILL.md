---
name: index-skill
description: Choose reusable tags and verify relative Markdown links when updating ReMe session, topic or project records.
---

# Maintain tags and links

Tags group related records. A link tells the reader where to find supporting evidence, a reproduction or a later result.

## 1. Choose tags for each file

Read the body and its `memory_tags`. Look up existing tags in the current target directory. Replace the example path with that directory.

```text
reme_list_tags(path="remefs://auto_memory/codex/abc", order_by="file_count")
```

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

Use relative links to accessible files. Reuse existing links and repair them after a move or merge. Keep an index-only overview to one link per detail file. Put explanations in the details.

## 3. Save and verify

- For a body edit in `reme_python`, get `v = reme.stat(p).version` and read `text = reme.cat(p).text`. Confirm the version is present and the passage is unique before calling `reme.tee(p, stdin=text.replace(old, new), expected_version=v)`. Preserve user edits and sources.
- For a tag change, use the full `remefs://` path `p`, the latest version `v` and the complete tag list. Reread and merge on conflict.

```text
reme_update_frontmatter(path=p, key="memory_tags", value=["shell", "redirection"], expected_version=v)
```

Read back the file and follow changed links. Update the overview's `description` only if missing or stale. After indexing, `reme_search(tags=["redirection"])` finds tagged files and `reme_traverse(path=p, direction="forward")` lists outgoing links. Use `backward` for incoming links. An index delay alone is no reason to repeat a write.
