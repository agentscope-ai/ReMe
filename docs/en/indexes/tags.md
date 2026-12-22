# Tag index

Monday says `timeout` and Tuesday says `timed out`. Give both notes the `mail` tag to find them together despite the different wording.

## Compare any and all

Use the [demo workspace](../quick_start.md#notes). When using [`update_frontmatter`](../file_system.md#frontmatter) for tags, set `key` to the configured tag field (default `memory_tags`). Pass the complete array of strings as `value`, including any tags to keep. Use `[]` to clear it. The file keeps the supplied values. The index normalizes them for lookup.

```bash
reme update_frontmatter path=remefs://project/mailer/mon.md key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mailer/tue.md key=memory_tags 'value=["mail","retry"]'
```

After the [refresh](../memory_search.md#refresh), run these three commands.

```bash
reme list_tags path=remefs://project/mailer
reme search 'tags=["mail","retry"]' tag_match=any path=remefs://project/mailer
reme search 'tags=["mail","retry"]' tag_match=all path=remefs://project/mailer
```

| Query | Result for the two sample files |
| --- | --- |
| `list_tags` | 2 files for `mail` and 1 for `retry` |
| `any`, the default | The union contains `mon.md` and `tue.md` |
| `all` | The intersection contains only `tue.md` |

With `tag_match=all`, a tag that exceeds the length limit or contains no letters or digits makes the whole search return no files. For example, `["mail","💡"]` matches neither note with `all` and both notes with `any`. The same rule applies when you add a keyword query.

## Read tag counts with list_tags {#list-tags}

To reuse a common tag in a project, sort by file count. Start with one tag per page to see how the counts work.

```bash
reme list_tags path=remefs://project/mailer order_by=file_count page_size=1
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
reme list_tags path=remefs://project/mailer order_by=file_count page_size=1 page=2
reme search path=remefs://project/mailer 'tags=["retry"]'
```

If you know the file path, inspect that note directly. Both `mail` and `retry` have a count of 1 in this scope.

```bash
reme list_tags path=remefs://project/mailer/tue.md
```

If `items` is empty and `range` is `[0, 0]`, check `total_pages`. For an out-of-range page, return to a valid page. If the total is zero, check the path, read access and YAML header. Recent edits can take time to appear after an [index refresh](../memory_search.md#refresh).

## How tags select files

The [Python tag index](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/tag/local.py) reads the configured tag array in the header, which defaults to `memory_tags`. Mentions in the body do not affect counts. The index folds case, joins words separated by whitespace with underscores and removes duplicates. For example, `Mail Retry` and `mail_retry` count as the same tag. By default the index keeps the first 3 distinct valid tags per file and skips tags longer than 64 characters.

One table maps paths to tags so an update can remove old associations. Another maps tags to paths for unions and intersections. A body-only edit leaves the header hash unchanged, so the index can reuse the tags and update the file version.

A tag-only query pages through existing, readable files. Add `query=accepted` and the [combined search](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/search.py) requires both indexes to use the same storage. It verifies candidate versions before [full-text ranking](./full_text.md), so a file with the wrong tag cannot occupy a result slot.

## What if another writer changes a note?

For shared notes, get `reme.stat(path).version` in [Python](../python.md) before reading and pass it as `expected_version` to `update_frontmatter`. A body edit also changes the version.

On conflict, the HTTP CLI (`cli_json=true`) reports `file_conflict` in `metadata.file_system.error.code`. If the version was already stale when the service read the file, `error.details.current_version` gives the version it saw. Use that version for an intentional replacement. If your edit depends on existing tags or text, get a fresh version and reread the note first. Retry with the complete tag list. The service preserves the body, so you never need to send it back.
