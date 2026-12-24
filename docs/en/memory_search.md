# Search notes

<a id="search-memory"></a>Use `search` to find relevant notes from a few words. Use `grep` or `rg` to verify an exact line before quoting it. For the team’s decision, [query the project summary](./context.md#examples).

Use the [two quick start notes](./quick_start.md#notes). Monday’s note says `timeout` and Tuesday’s says `timed out`. Try finding each one.

```bash
reme search query=timeout path=remefs://project/mailer limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

The first command reads a [background index](#refresh). If you just saved the notes, give it time to refresh. The second reads the files directly. Once indexed, the first finds `mon.md` and the second finds `tue.md`. Different wording can hide a useful result. If the first search comes up empty, try another distinctive term such as `accepted`.

![Full text, tags and links come from notes. The context index uses SUMMARY.md.](../figure/reme5/index.svg)

## Choose a tool by clue {#indexes}

| Clue | Tool | What to check |
| --- | --- | --- |
| Exact wording | `rg -n` or `grep -n` in [Shell](./shell.md) | Current line numbers |
| Keywords | `search query=…` | Passages from files ranked by the [full-text index](./indexes/full_text.md) |
| Topic | `list_tags`, `search tags=…` | Notes grouped by the [tag index](./indexes/tags.md) despite different wording |
| File path | `traverse` | Outgoing links and backlinks in the [link graph index](./indexes/links.md) |
| Session, project, global or plugin memory | `list_context` | Summary bodies in the [context index](./indexes/context.md) |

Both the `file_system` and `default` presets maintain full-text, tag, link graph and context indexes for project, session, global and plugin memory. Raw conversations under `resource/` stay out of full-text ranking.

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

Adding tags inserts a header and shifts the line numbers. Copy the two quick start notes to a separate `mail-tags` directory so the original lines stay in place.

```bash
reme shell <<'SH'
src=remefs://project/mailer
dst=remefs://project/mail-tags
mkdir "$dst" && cp "$src/mon.md" "$src/tue.md" "$dst"
SH
```

**Stop if the directory exists or the copy fails.** [Inspect the headers](./memory_files.md#list-frontmatter) to confirm these are your practice copies, or choose a fresh directory. The next commands replace the tag lists. Both notes concern mail, but only Tuesday mentions a retry test.

```bash
reme update_frontmatter path=remefs://project/mail-tags/mon.md \
  key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mail-tags/tue.md \
  key=memory_tags 'value=["mail","retry"]'
```

After the index refreshes, [`list_tags`](../../reme/steps/index/list_tags.py) reports how many notes use each tag. Expect two for `mail` and one for `retry`.

```bash
reme list_tags path=remefs://project/mail-tags
```

| Goal | Condition | Expected files |
| --- | --- | --- |
| Either topic | `tag_match=any`, the default | Both notes |
| Both tags on one file | `tag_match=all` | Tuesday only |
| Mail notes mentioning acceptance | `tags` with `query=accepted` | Tuesday’s passage |

```bash
reme search path=remefs://project/mail-tags 'tags=["mail","retry"]' tag_match=all
reme search path=remefs://project/mail-tags 'tags=["mail"]' query=accepted
```

Notice the new line numbers in the second result. The header moved the body down. Use the latest line numbers when checking the source.

For a file list, leave out `query` and `context_lines`. Request one file per page and open page two.

```bash
reme search 'tags=["mail","retry"]' path=remefs://project/mail-tags limit=1 page=2
```

The results are ordered by path. Expect `tue.md` under `items` and a value of 2 for both `total_files` and `total_pages`. Tag-only searches allow a `limit` of up to 1000.

## Which decisions cite this evidence? {#links}

Return to the original `mailer` directory. If Tuesday’s record needs correcting, which decisions need review? Create a note that cites it. If it exists, inspect it before proceeding.

```bash
reme shell <<'SH'
echo 'Keep one retry. See [server log](tue.md).' |
  tee --create-only remefs://project/mailer/decision.md
SH
```

After the index refresh, follow the link from either end.

```bash
reme traverse path=remefs://project/mailer/decision.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

- `forward` follows the decision to `tue.md`.
- `backward` returns `decision.md` and any other note citing Tuesday’s record, including the [project summary](./quick_start.md#summary) if it links there.

[`traverse`](../../reme/steps/index/traverse.py) follows explicit links. Discussing the same topic alone creates no edge. For the current project decision run `reme list_context type=project project_name=mailer`. The note you created is an ordinary file. Only [eligible summaries](./indexes/context.md) appear in context queries.

## Refine a broad or empty search {#refine}

In `mail-tags`, the copy of Tuesday’s note has the `retry` tag but uses the words `timed out`. In the two sample notes, the first query finds nothing because it also requires `timeout` in the body. Keep the tag and try `accepted` to find Tuesday’s confirmation that the server received the message.

```bash
reme search path=remefs://project/mail-tags 'tags=["retry"]' query=timeout
reme search path=remefs://project/mail-tags 'tags=["retry"]' query=accepted
```

| What you see | Next step |
| --- | --- |
| Many files match just one common term | Narrow `path` or add a known tag. A subset of the query terms can still match. |
| You need every tag on the same file | Use `tag_match=all`. Switch to `any` to broaden the search. |
| A tag-only search returns empty `items` | Check `total_pages` for an out-of-range page. If it is zero, check `list_tags` in the same directory. |
| A new header value is missing from keyword results | `query` searches bodies. Use `tags` for indexed tags and read the source for other custom fields. |
| You just edited a file or see `Index rebuilding` | Read the file directly. Retry after the [index refresh](#refresh) or rebuild finishes. |

## When changes become visible {#refresh}

To verify an edit immediately, read the file with `cat` or inspect tags with `list_frontmatter`. If [search](../../reme/steps/index/search.py) still misses a saved note, run this check.

```bash
reme health_check cli_json=true
```

Look under `metadata.health.components` for `keyword_index`, `tag_index`, `file_graph` or `context_index`. An `index_ready` value of `false` means the index is unavailable. A ready index can still have recent edits queued.

Edits made through ReMe notify [index maintenance](../../reme/steps/index/maintenance.py). External edits to Local files may need to wait for the next directory check. See [Index architecture](./indexes/overview.md) for why indexes can update at different times.

## Does an earlier decision still apply? {#decision}

Suppose the team adds two test results. Tuesday’s test produced one delivery per ID. After a restart on Wednesday it produced two. Check the evidence and the policy separately.

```bash
reme search query=retry path=remefs://project/mailer
reme list_context type=project project_name=mailer
```

The first command ranks matches by relevance. An old note may come first. The second reads the saved project summary. **Neither call chooses the latest decision or rewrites the summary.**

- Without a summary, read the two most relevant notes. [Write a summary](./quick_start.md#summary) or [bind the project](./project_memory.md#bind) for future conversations.
- If the summary and test disagree, [check the cited evidence](./context.md#evidence). Once you confirm the decision is stale, [edit the affected text](./memory_files.md#patch) and spell out the restart condition.
