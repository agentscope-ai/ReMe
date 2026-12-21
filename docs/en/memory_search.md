# Trace a search result to its source

Monday’s [sample note](./quick_start.md) uses `timeout` and Tuesday’s uses `timed out`. Try finding both.

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

![Full text, tags and links come from notes. The context index also reads session activity.](../figure/reme5/index.svg)

## Choose a tool by clue {#indexes}

| Clue | Tool | What to check |
| --- | --- | --- |
| Exact wording | `rg -n` or `grep -n` in [Shell](./shell.md) | Current line numbers |
| Keywords | `search query=…` | Passages from files ranked by the [full-text index](./indexes/full_text.md) |
| Topic | `list_tags`, `search tags=…` | Notes grouped by the [tag index](./indexes/tags.md) despite different wording |
| File path | `traverse` | Outgoing links and backlinks in the [link graph index](./indexes/links.md) |
| Session, project or global scope | `list_context` | Activity and overviews in the [context index](./context.md) |

The `file_system` preset maintains full-text, tag and link graph indexes under `project/`. The `default` preset extends these three indexes to session and global notes and enables the context index. Raw conversations under `resource/` stay out of full-text ranking.

## Choose search parameters {#search}

`search` covers readable, indexed Markdown notes. Use `path` for a single file or a directory and its descendants. `limit` defaults to 5 files. Multiple passages in one file count as one result.

| Goal | Parameters | Result |
| --- | --- | --- |
| Find evidence in note bodies | `query`, optionally `context_lines` | Files ranked by relevance, with paths, line ranges and excerpts |
| Find evidence on a tagged topic | `query` and `tags` | Files filtered by tag before keyword ranking |
| List tagged files | `tags` alone, optionally `page` | Files and their tags in path order, with file and page counts |

## Follow a keyword hit back to the file {#evidence}

To find out whether the server received the message, try two words likely to appear in the note, `mail accepted`. For code or logs, start with a full function name, an error code or a distinctive phrase. The default tokenizer keeps identifiers such as `send_mail` intact, so searching for `mail` alone can miss them.

Start with the top file and set `context_lines` to 0 to locate the matching lines.

```bash
reme search query="mail accepted" path=remefs://project/mailer limit=1 context_lines=0
```

With the original quick-start notes, before adding YAML headers, expect this excerpt.

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

Tuesday’s note says `accepted mail`. The words appear in reverse order and still match. Both occur on one line, so Tuesday ranks above Monday, which mentions only `mail`. Use `rg` in [Shell](./shell.md) to verify an exact phrase.

`[1-1]` means the excerpt starts and ends on line 1 of the source. To see what follow-up work was planned, copy the returned path and read through line 3.

```bash
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
```

You can also request context in the search itself. `context_lines` adds two lines on each side by default. Touching or overlapping passages merge. A range of `[1-3]` displays three lines even if only one contains a match. Omit `page` whenever you pass `query`.

## Filter by tag {#tags}

To cover both `timeout` and `timed out`, give both notes the `mail` tag in the [tag example](./indexes/tags.md). After the indexes refresh, use this combined query to find the note about the server accepting the email.

```bash
reme search query=accepted 'tags=["mail"]'
```

Expect `remefs://project/mailer/tue.md` and `The server accepted mail 42 before the client timed out.`. Adding a header shifts the line numbers. To see who cited that observation, try a [backlink query](./indexes/links.md). See the [index Skill](./reference/skills.md) for more examples.

To list tagged files, omit `query` and `context_lines`. Any matching tag qualifies by default. Set `tag_match=all` to require every supplied tag on the same file. This setting applies only to tags.

```bash
reme search 'tags=["mail","retry"]' path=remefs://project/mailer limit=1 page=2
```

With the two sample notes and one file per page, `items` on page 2 contains `tue.md` and its tags. Both `total_files` and `total_pages` are 2. Tag-only searches allow up to 1000 files per page.

## Refine a broad or empty search {#refine}

Tuesday’s note has the `retry` tag but uses the words `timed out`. In the two sample notes, the first query finds nothing because it also requires `timeout` in the body. Keep the tag and try `accepted` to find Tuesday’s confirmation that the server received the message.

```bash
reme search path=remefs://project/mailer 'tags=["retry"]' query=timeout
reme search path=remefs://project/mailer 'tags=["retry"]' query=accepted
```

| What you see | Next step |
| --- | --- |
| Many files match just one common term | Narrow `path` or add a known tag. A subset of the query terms can still match. |
| You need every tag on the same file | Use `tag_match=all`. Switch to `any` to broaden the search. |
| A tag-only search returns empty `items` | Check `total_pages` for an out-of-range page. If it is zero, check `list_tags` in the same directory. |
| A new header value is missing from keyword results | `query` searches bodies. Use `tags` for indexed tags and read the source for other custom fields. |
| You just edited a file or see `Index rebuilding` | Read the file directly. Retry after the [index refresh](#refresh) or rebuild finishes. |

## When changes become visible {#refresh}

Edits through ReMe notify the indexes. The `refresh_indexes` job processes queued changes. At startup and on a schedule, `reconcile_indexes` compares source versions to recover missing, changed and deleted entries. External edits may wait for that check.
