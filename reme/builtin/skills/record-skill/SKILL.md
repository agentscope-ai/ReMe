---
name: record-skill
description: Update a ReMe handoff, topic or project record so the next reader can find the latest conclusions and evidence in OVERVIEW.md.
---

# Update the record

Preserve user edits and source fields. Make the current conclusion, its evidence and any open question easy to find.

## 1. Decide whether a change is worth recording

Keep changes that will help someone understand the user, make a decision or continue the work. Honor explicit requests to remember or forget something.

- Skip greetings, thanks, repeated facts and retries that reveal nothing new. If the status is unchanged but a blocker or prerequisite is newly confirmed, add that reason once. Leave a header-only overview empty when there is nothing useful to add.
- Avoid rewriting files just to rephrase, refresh dates or adjust formatting unless requested.
- Edit only what changed. A simple “OK” rarely needs recording. If it settles a pending choice, record the decision.
- Update the original passage. For example, replace “reproduce the redirect failure” with “redirection fails when the target directory is read-only” once verified.
- Compare dates, versions and working directories before resolving a conflict. Keep the latest verified result for each set of conditions. Mark uncertainty explicitly.
- Merge duplicates and remove stale claims, completed tasks and incidental steps. For each key claim from a transcript, keep its resource_path, generation, turn_id and ranges together when moving or merging details.

## 2. Choose where to write

Read the assigned `OVERVIEW.md`. Pass its parent directory to `reme_list_notes`, for example `reme_list_notes(path="remefs://auto_memory/codex/abc")`. Use names and summaries to select related details, then open those files to verify the text. If a summary is empty, use the filename and overview links. Check for unlinked notes before creating one.

**Keep a short record in `OVERVIEW.md`.** Use headings until the edited record becomes hard to navigate.

**Split a long record by topic.** Give each topic one Markdown file beside `OVERVIEW.md`. Keep the overview's front matter. Its body becomes an index with one relative link per file.

```markdown
- [Shell redirection](./shell-redirection.md)
- [Session search ranking](./search-ranking.md)
```

**Keep at most 20 detail files**. Count the listed notes except `OVERVIEW.md`. Update the matching file first. Combine related material under headings in an existing file. A reproduction, its cause and the test results belong together. Create a file only for an unrelated topic. At the limit, merge related files or retire obsolete ones before adding another. Preserve valid evidence.

## 3. Save and verify

**Use `reme_apply_patch(patch=patch)` for Markdown body text and `reme_update_frontmatter` to set one custom front matter field at a time.** Omit the YAML header and its delimiters from patches.
Patches to `OVERVIEW.md` can only update the body. Only detail notes may be added, moved or deleted. Use an unused `.md` path when adding or moving a note.

Use the supplied `remefs://` URI for the overview. It already exists. For an empty body, prefix every line after `@@` with `+`, including blank lines.

```text
*** Begin Patch
*** Update File: remefs://auto_memory/codex/abc/OVERVIEW.md
@@
+Verification passed.
*** End Patch
```

For corrections use `-old line` and `+new line` under `@@`, with adjacent context for repeated lines. Preserve handwritten lines verbatim unless asked to change them. Use `*** Add File` only for new details. Read back the facts, sources and links. Reread before retrying a failed patch.

To rename a detail, put `*** Move to: URI` just below `*** Update File: URI` and include a hunk. For a pure rename, use an unchanged context line after `@@`. After merging details, verify the retained text and update links before using `*** Delete File: URI` on the obsolete detail.

For each new or substantially revised detail, give the topic in `name` and summarize the conclusion and its conditions in one sentence in `description`. Set only missing or stale fields. Leave unrelated notes untouched. Here `p` is the full URI of a new detail note.

```text
reme_update_frontmatter(path=p, key="name", value="Shell redirection")
reme_update_frontmatter(path=p, key="description", value="Output redirection fails when the target directory is read-only.")
```

Check overview links and the summary even after a detail-only edit. Update the overview’s `description` only if missing or stale, covering current conclusions and blockers. Read back the saved changes.
