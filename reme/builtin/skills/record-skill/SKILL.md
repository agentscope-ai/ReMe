---
name: record-skill
description: Update a ReMe handoff, topic or project record so the next reader can find the latest conclusions and evidence in OVERVIEW.md.
---

# Update the record

Start with the assigned `OVERVIEW.md` and relevant details. Preserve user edits and source fields. Make the current conclusion, its evidence and any open question easy to find.

## 1. Decide whether a change is worth recording

Keep changes that will help someone understand the user, make a decision or continue the work. Honor explicit requests to remember or forget something.

- Skip greetings, thanks, repeated facts and retries that reveal nothing new. Leave a header-only overview empty when there is nothing useful to add.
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

1. Save the details with their sources. Check each file's version before editing. On conflict, reread and merge.
2. Read back the details, check each link and list every file once. Remove obsolete copies only after verifying the merged text and updated links.
3. After editing the overview or its details, check `description` on `OVERVIEW.md`. Update it only if missing or stale. Summarize the entire record, including any current blocker or next step. Use its full `remefs://` path `p` and latest version `v`.

```text
reme_update_frontmatter(path=p, key="description", value=summary, expected_version=v)
```

Read back the saved result.
