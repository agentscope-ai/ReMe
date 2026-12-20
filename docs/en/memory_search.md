# Trace a search result to its source

Monday’s [sample note](./quick_start.md) uses `timeout` and Tuesday’s uses `timed out`. Try finding both.

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/*.md"
```

## Filter by tag {#tags}

Give related notes a shared tag when authors use different terms. Try this in the demo workspace. The first command replaces the entire tag list, so merge existing tags first on your own notes.

```bash
reme update_frontmatter path=remefs://project/tue.md key=memory_tags 'value=["mail"]'
```

Tag updates are asynchronous. After the index refreshes, expect the tag `mail` and the path `project/tue.md`. If results are empty, check the file header and retry after a refresh.

```bash
reme list_tags path=remefs://project
reme search 'tags=["mail"]'
reme traverse path=remefs://project/tue.md direction=backward depth=1
```

`traverse` looks for links pointing to Tuesday’s note. Empty results are expected without incoming links. The example’s plain line numbers do not create graph edges. See the [index Skill](./reference/skills.md).

## When a note is missing

Use `cat` to confirm the path and content, then check the preset’s indexed directories. Keyword, tag and graph indexes derive from files. Allow time for a refresh after writing. Inspect refresh logs while keeping the original workspace intact.
