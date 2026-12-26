# Tag index

Monday says `timeout` and Tuesday says `timed out`. Give both notes the `mail` tag to find them together despite the different wording.

![Mail covers both notes and retry covers Tuesday. Matching any tag returns both notes. Matching all returns Tuesday alone.](../../figure/reme5/tags.svg)

## How tags select files

The [tag index](../../../reme/components/index/tag/local.py) reads `memory_tags` from the header by default. Words in the body do not count. It treats `Mail Retry` and `mail_retry` as the same tag and tracks the mapping in both directions.

```text
mon.md → mail          mail  → mon.md, tue.md
tue.md → mail, retry   retry → tue.md
```

Removing `retry` from Tuesday drops just that association. A body-only edit updates the version and reuses existing tags.

[Defaults](../../../reme/components/index/tag/base.py) allow 64 characters per tag and 20 tags per note. For direct file edits the index takes the first 20 valid distinct tags. `update_frontmatter` rejects a list still over the limit after normalization and deduplication.

The length limit applies after joining whitespace with underscores and again after case folding. For example, with a six-character limit, `Straße` expands to `strasse` and is excluded. Every tag returned by `list_tags` can be used as a search term.

## Compare any and all

Complete the [tag exercise](../memory_search.md#tags), then compare the two filters on the `mail-tags` copies.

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

With `tag_match=all`, a tag that exceeds the length limit or contains no letters or digits makes the whole search return no files. For example, `["mail","💡"]` matches neither note with `all` and both notes with `any`. The same rule applies when you add a keyword query.

For a keyword search, omit `tags` or pass `tags=[]` to search without a tag filter. With `tags=["   "]`, the only tag is blank, so both `all` and `any` return no files.

## Read tag counts with list_tags {#list-tags}

Sort by file count and request one tag per page.

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1
```

```json
{
  "total_tags": 2,
  "total_pages": 2,
  "page": 1,
  "range": [1, 1],
  "items": [["mail", 2]]
}
```

- `["mail", 2]` means two readable files have `mail`. Each file counts once per tag and can contribute to several tags.
- `total_tags` counts distinct tags. `range` is one-based and inclusive.
- Tags default to ascending name order. `order_by=file_count` defaults to descending counts. Use `order=asc` to reverse counts. Ties always use ascending names.

The second page should contain `["retry", 1]`. Use `search` to find the file.

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1 page=2
reme search path=remefs://project/mail-tags 'tags=["retry"]'
```

On Tuesday’s file alone, both counts are 1.

```bash
reme list_tags path=remefs://project/mail-tags/tue.md
```

## Why filter tags before ranking?

Both bodies contain `mail`, but only Tuesday has the `retry` tag. Ask for a single file to see which note qualifies for ranking.

```bash
reme search query=mail 'tags=["retry"]' path=remefs://project/mail-tags limit=1 context_lines=0
```

[Combined search](../../../reme/steps/index/search.py) requires both indexes to use the same storage. Only `tue.md` qualifies for [full-text ranking](./full_text.md) after tag filtering. If its tags have refreshed while the full-text index still holds the previous version, the combined query temporarily skips that file. Retry after refresh. Adding frontmatter also shifts the reported line numbers.

The [tag index](../../../reme/components/index/tag/local.py) counts only files within the requested path that the caller can read and whose contents still match the index. Two callers with different permissions may see different counts in the same directory.

## What if another writer changes a note?

Use `json.loads(reme.stat("--json", path))["version"]` in [Python](../python.md) before reading the note. Pass `expected_version` and the entire tag list to [`update_frontmatter`](../memory_files.md#frontmatter). After `file_conflict`, fetch the version again, reread and merge the tags, then resubmit. A body edit also changes the version.
