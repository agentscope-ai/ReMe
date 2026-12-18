---
name: record-skill
description: Update a ReMe handoff, topic or project record so the next reader can find the latest conclusions and evidence in OVERVIEW.md.
---

# Update the record

Start with the assigned `OVERVIEW.md` and relevant details. Preserve user edits and source fields. Make the current conclusion, its evidence and any open question easy to find.

## 1. Decide whether a change is worth recording

Keep changes that will help someone understand the user, make a decision or continue the work. Honor explicit requests to remember or forget something.

- Skip greetings, thanks, repeated facts and retries that reveal nothing new. If the status is unchanged but a blocker or prerequisite is newly confirmed, add that reason once. Leave a header-only overview empty when there is nothing useful to add.
- Avoid rewriting files just to rephrase, refresh dates or adjust formatting unless requested.
- Edit only what changed. A simple “OK” rarely needs recording. If it settles a pending choice, record the decision.
- Update the original passage. For example, replace “reproduce the redirect failure” with “redirection fails when the target directory is read-only” once verified.
- Compare dates, versions and working directories before resolving a conflict. Keep the latest verified result for each set of conditions. Mark uncertainty explicitly.
- Merge duplicates and remove stale claims, completed tasks and incidental steps. For each key claim from a transcript, keep its resource_path, generation, turn_id and ranges together when moving or merging details.

## 2. Choose where to write

**Keep a short record in `OVERVIEW.md`.** Use headings until the edited record becomes hard to navigate.

**Split a long record by topic.** Give each topic one Markdown file beside `OVERVIEW.md`. Keep the overview's front matter. Its body becomes an index with one relative link per file.

```markdown
- [Shell redirection](./shell-redirection.md)
- [Session search ranking](./search-ranking.md)
```

**Keep at most 20 detail files**, excluding the overview. Update the matching file first. Combine related material under headings in an existing file. A reproduction, its cause and the test results belong together. Create a file only for an unrelated topic. At the limit, merge related files or retire obsolete ones before adding another. Preserve valid evidence.

## 3. Save and verify

**Use `reme_apply_patch(patch=patch)` for body text and `reme_update_frontmatter` for descriptions and tags.** Shell and Python are read-only in this task. Exclude YAML and its delimiters from patches.

Remove `remefs://` from the actual target path in the patch. The overview already exists. For an empty body, use `*** Update File` and start every line after `@@` with `+`, even blank lines. Never use `---` as context.

```text
*** Begin Patch
*** Update File: auto_memory/codex/abc/OVERVIEW.md
@@
+Verification passed.
*** End Patch
```

For corrections use `-old line` and `+new line` under `@@`, with adjacent context for repeated lines. Preserve handwritten lines verbatim unless asked to change them. Use `*** Add File` only for new details. Read back the facts, sources and links. Reread before retrying a failed patch.

Check the overview even after a detail-only edit. If the description is missing or stale, summarize the saved facts and blockers using the full `remefs://` path and read back the result.

```text
reme_update_frontmatter(path=p, key="description", value=summary)
```
