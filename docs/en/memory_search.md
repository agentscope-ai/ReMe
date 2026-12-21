# Trace a search result to its source

Monday’s [sample note](./quick_start.md) uses `timeout` and Tuesday’s uses `timed out`. Try finding both.

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

![Keyword, tag and link indexes lead back to files](../figure/reme5/index.svg)

## Filter by tag {#tags}

Give related notes a shared tag when authors use different terms. Try this in the demo workspace. The first command replaces the entire tag list, so merge existing tags first on your own notes.

```bash
reme update_frontmatter path=remefs://project/mailer/tue.md key=memory_tags 'value=["mail"]'
```

For shared notes, get `reme.stat(path).version` in [Python](./python.md) before reading and pass it as `expected_version` to `update_frontmatter`. A body edit also changes the version.

On conflict, the HTTP CLI (`cli_json=true`) reports `file_conflict` in `metadata.file_system.error.code`. If the version was already stale when the service read the file, `error.details.current_version` gives the version it saw. Use that version for an intentional replacement. If your edit depends on existing tags or text, get a fresh version and reread the note first. Retry with the complete tag list. The service preserves the body, so you never need to send it back.

Tag updates are asynchronous. After the index refreshes, expect the tag `mail` and the path `remefs://project/mailer/tue.md`. If results are empty, check the file header and retry after a refresh.

```bash
reme list_tags path=remefs://project/mailer
reme search 'tags=["mail"]'
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

`traverse` looks for links pointing to Tuesday’s note. Empty results are expected without incoming links. The example’s plain line numbers do not create graph edges. See the [index Skill](./reference/skills.md).

## Verify a backlink

Use the full `remefs://` URI in the patch header and a relative link in the note. Let the index refresh before querying again.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/links.md
+[See Tuesday](tue.md)
*** End Patch
PATCH
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

Expect the edge `remefs://project/mailer/links.md -> remefs://project/mailer/tue.md`. Editing frontmatter can shift body line numbers. Verify the original text before citing it.

## When a note is missing

Use `cat` to confirm the path and content, then check the preset’s indexed directories. Keyword, tag and graph indexes derive from files. Allow time for a refresh after writing. Inspect refresh logs while keeping the original workspace intact.
