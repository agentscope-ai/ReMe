# Index architecture

A note can be readable with `cat` while `search` is still catching up. Even after search finds the note, `list_context` can be empty because it looks for saved summaries.

![Full text, tags and links come from notes. The context index uses SUMMARY.md.](../../figure/reme5/index.svg)

## What can one note tell you?

Start with the [two mail notes](../quick_start.md#notes). Keep the originals, use copies for tags and create separate files for references and the project summary.

| Question | What the index keeps | Query |
| --- | --- | --- |
| Who recorded `accepted`? | The [full-text index](./full_text.md) tracks body terms and their locations | `search query=accepted` |
| Which notes discuss email? | The [tag index](./tags.md) associates header tags with paths | `list_tags` and `search tags=…` |
| Which decisions depend on Tuesday’s note? | The [link graph](./links.md) stores sources, targets and anchors | `traverse` |
| How many retries did the team choose? | The [context index](./context.md) organizes existing summaries by scope | `list_context` |

The [file system plugin](../../../reme/plugins/file_system/plugin.yaml) points all four indexes at Markdown files under session, project, global and plugin memory roots. Raw transcripts in `resource/` are outside these roots. The context index also requires a recognized summary name and directory depth.

## How does a write become searchable?

1. **Queue the path.** When ReMe saves `project/mailer/tue.md`, the [file system](../../../reme/plugins/file_system/components/file_system/service.py) notifies affected [indexes](../../../reme/plugins/file_system/components/index/base.py). Each queues the path once and skips internal files.
2. **Batch changes.** `index.changes` wakes `refresh_indexes`. The default coalescing window is 0.25 seconds. The [maintenance step](../../../reme/plugins/file_system/steps/maintenance.py) processes indexes in sequence and can reuse file lists and content. Queueing and reading take additional time.
3. **Update changed parts.** Within a batch and access scope, indexes share [reads and parsing](../../../reme/plugins/file_system/components/index/source.py) up to a memory limit. A hash covers the entire file. Tag-only edits reuse body postings and links. Indexes publish independently and can briefly disagree.

For example, `touch` changes timestamps. If a file has the same size but a different change token, queries check its contents. A matching hash keeps the result visible. A read conflict during a rebuild preserves the last published snapshot and schedules a retry.

## Refresh, reconcile or rebuild?

| Operation | Trigger | Work involved |
| --- | --- | --- |
| Refresh | Writes, moves, removals or metadata updates through ReMe | Update or remove records for queued paths |
| Reconcile | Startup, scheduled checks, subtree changes or queue overflow | Skip reads only for unchanged reliable tokens. Otherwise check the bytes. Infer deletions from missing paths only after a complete scan |
| Rebuild | Missing or invalid snapshot | Regenerate the affected index from source files |

Direct edits to Local files may bypass notifications. By default `reconcile_indexes` checks files at startup and daily at 03:00 UTC. A queue exceeding 8,192 paths also triggers reconciliation.

Source scans skip symbolic links and special files. If a link replaces an indexed note, reconciliation removes the old record without reading the target. Shell still rejects access through the link.

If a name contains a backslash or newline, or its encoded URI exceeds 4,096 bytes, the scan logs and skips that entry. Ordinary file operations still enforce the same path rules. A file larger than `max_file_bytes` is skipped. If a directory read is incomplete or the shared read budget runs out, the index reports the failure and keeps the previous snapshot for a retry.

Startup tries to restore [snapshots](../../../reme/plugins/file_system/components/index/snapshot.py) and [Rust postings](../../../reme/plugins/file_system/components/index/keyword/snapshot.py). Rebuilding reads source files without calling a model.

When an embedded application disables scheduling, the [query step](../../../reme/plugins/file_system/steps/search.py) reconciles only the required indexes before querying. A tag-only lookup checks just the tag index.

## What if a readable file is missing from results? {#missing}

```bash
reme health_check --json
reme shell cmd="cat remefs://project/mailer/tue.md"
reme search query=accepted path=remefs://project/mailer
```

`answer.ready` reports worker readiness. Rebuilding indexes and pending updates can delay search results. Read the file through Shell, then repeat the query.
