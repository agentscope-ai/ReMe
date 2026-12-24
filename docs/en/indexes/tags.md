# Tag index

Monday says `timeout` and Tuesday says `timed out`. Give both notes the `mail` tag to find them together despite the different wording.

![Mail covers both notes and retry covers Tuesday. Matching any tag returns both notes. Matching all returns Tuesday alone.](../../figure/reme5/tags.svg)

## How tags select files

The [Python tag index](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/tag/local.py) reads the configured tag array in the header, which defaults to `memory_tags`. Mentions in the body do not affect counts. The index folds case, joins words separated by whitespace with underscores and removes duplicates. For example, `Mail Retry` and `mail_retry` count as the same tag. The [defaults](../../../reme/components/index/tag/base.py) allow 20 distinct tags per file and 64 characters per tag. For edits made directly in Markdown, the index keeps the first 20 distinct valid tags after [parsing the header](../../../reme/components/index/markdown.py). A list submitted through `update_frontmatter` is rejected if it exceeds the limit after normalization.

One table maps paths to tags so an update can remove old associations. Another maps tags to paths for unions and intersections. A body-only edit leaves the header hash unchanged, so the index can reuse the tags and update the file version.

Read the Tuesday entry in both directions. Removing `retry` later drops `tue.md` from that tag’s path set while preserving its association with `mail`.

```text
mon.md → mail          mail  → mon.md, tue.md
tue.md → mail, retry   retry → tue.md
```

## Compare any and all

First [copy the demo notes](../memory_search.md#tags) into `mail-tags`. Only edit those copies. When using [`update_frontmatter`](../memory_files.md#frontmatter) for tags, set `key` to the configured tag field (default `memory_tags`). Pass the complete array of strings as `value`, including any tags to keep. Use `[]` to clear it. The file keeps the supplied values. The index normalizes them for lookup.

```bash
reme update_frontmatter path=remefs://project/mail-tags/mon.md key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mail-tags/tue.md key=memory_tags 'value=["mail","retry"]'
```

After the [refresh](../memory_search.md#refresh), run these three commands.

```bash
reme list_tags path=remefs://project/mail-tags
reme search 'tags=["mail","retry"]' tag_match=any path=remefs://project/mail-tags
reme search 'tags=["mail","retry"]' tag_match=all path=remefs://project/mail-tags
```

| Query | Result for the two sample files |
| --- | --- |
| `list_tags` | 2 files for `mail` and 1 for `retry` |
| `any`, the default | The union contains `mon.md` and `tue.md` |
| `all` | The intersection contains only `tue.md` |

## Read tag counts with list_tags {#list-tags}

To reuse a common tag in a project, sort by file count. Start with one tag per page to see how the counts work.

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1
```

After tagging the two sample notes and waiting for the index to refresh, expect this first page.

```json
{
  "total_tags": 2,
  "total_pages": 2,
  "page": 1,
  "range": [1, 1],
  "items": [["mail", 2]]
}
```

- `["mail", 2]` means two readable notes in the directory carry `mail`. Repeated copies of a tag in one file count once. One file can carry several tags, so adding the counts can count a file more than once.
- `total_tags` counts distinct tags. With `page_size=1`, the two tags occupy two pages. `range` gives the first and last positions on this page in the sorted list, starting at 1 and including both ends.
- The default is ascending tag name. `order_by=file_count` puts common tags first. Add `order=asc` for the least common tags first. Ties always use ascending tag name.

Keep the path, sort and page size fixed. Change only `page` to 2 to get `["retry", 1]`. Pass the tag name to `search` with the same path to find the note.

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1 page=2
reme search path=remefs://project/mail-tags 'tags=["retry"]'
```

If you know the file path, inspect that note directly. Both `mail` and `retry` have a count of 1 in this scope.

```bash
reme list_tags path=remefs://project/mail-tags/tue.md
```

If `items` is empty and `range` is `[0, 0]`, check `total_pages`. For an out-of-range page, return to a valid page. If the total is zero, check the path, read access and YAML header. Recent edits can take time to appear after an [index refresh](../memory_search.md#refresh).

## Why filter tags before ranking?

Both bodies contain `mail`, but only Tuesday has the `retry` tag. Ask for a single file to see which note qualifies for ranking.

```bash
reme search query=mail 'tags=["retry"]' path=remefs://project/mail-tags limit=1 context_lines=0
```

[Combined search](../../../reme/steps/index/search.py) requires both indexes to use the same storage. Only `tue.md` qualifies for [full-text ranking](./full_text.md) after tag filtering. If its tags have refreshed while the full-text index still holds the previous version, the combined query temporarily skips that file. Retry after refresh. Adding frontmatter also shifts the reported line numbers.

[Tag counts](../../../reme/steps/index/list_tags.py) apply path, access and file version checks before counting. Two callers with different permissions may see different counts in the same directory.

## What if another writer changes a note?

For shared notes, get `json.loads(reme.stat(path))["version"]` in [Python](../python.md) before reading and pass it as `expected_version` to [`update_frontmatter`](../../../reme/steps/file_system/update_frontmatter.py). A body edit also changes the version.

On conflict, the HTTP CLI (`cli_json=true`) reports `file_conflict` in `metadata.file_system.error.code`. If the version was already stale when the service read the file, `error.details.current_version` gives the version it saw. Use that version for an intentional replacement. If your edit depends on existing tags or text, get a fresh version and reread the note first. Retry with the complete tag list. The service preserves the body, so you never need to send it back.
