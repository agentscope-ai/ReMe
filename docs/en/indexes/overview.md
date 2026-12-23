# Index architecture

Right after you save Tuesday’s note, `cat` can show the server record while `search` still misses it. Later, a successful search can coexist with an empty `list_context`. **Indexes update asynchronously, and each one selects different information.**

## What can one note tell you?

Start with the [two original notes](../quick_start.md#notes). The next guides add tags, connect notes with links and finally record the project decision.

| Question | What the index keeps | Query |
| --- | --- | --- |
| Who recorded `accepted`? | The [full-text index](./full_text.md) tracks body terms and their locations | `search query=accepted` |
| Which notes discuss email? | The [tag index](./tags.md) associates header tags with paths | `list_tags` and `search tags=…` |
| Which decisions depend on Tuesday’s note? | The [link graph](./links.md) stores sources, targets and anchors | `traverse` |
| How many retries did the team choose? | The [context index](./context.md) organizes existing summaries by scope | `list_context` |

The [built-in configuration](../../../reme/builtin/config/file_system.yaml) points all four indexes at Markdown files under session, project, global and plugin memory roots. Raw transcripts in `resource/` are outside these roots. The context index also requires a recognized summary name and directory depth.

## How does a write become searchable?

Follow an edit to `project/mailer/tue.md` made through ReMe.

1. **Commit the file.** After storage commits the write, the [file system](../../../reme/components/file_system/service.py) routes notifications by change type and directory. It excludes derived storage and index directories to avoid triggering updates recursively.
2. **Combine paths.** Each [index](../../../reme/components/index/base.py) holds its own pending paths. Three consecutive edits to the same file need only one pending entry. Maintenance reads the current version of that path.
3. **Read and parse.** An `index.changes` event wakes `refresh_indexes`. The default 0.25-second window coalesces notifications. Queueing and I/O also affect visibility. The [maintenance step](../../../reme/steps/index/maintenance.py) visits indexes in order and can share inventories and parsed documents across compatible scans.
4. **Publish separately.** The [source reader](../../../reme/components/index/source.py) separates header and body, hashes each and tracks the body’s line offset. If only the tags change, the graph can reuse existing edges. Each index publishes independently, so queries can briefly see different versions.

## Refresh, reconcile or rebuild?

| Operation | Trigger | Work involved |
| --- | --- | --- |
| Refresh | Writes, moves, removals or metadata updates through ReMe | Update or remove records for queued paths |
| Reconcile | Startup, scheduled checks, subtree changes or queue overflow | Compare the inventory against indexed versions to discover additions, changes and deletions |
| Rebuild | Missing or invalid snapshot | Regenerate the affected index from source files |

Editing a Local file outside ReMe can bypass notifications. By default, `reconcile_indexes` checks sources at startup and daily at 03:00. If an index exceeds the default limit of 8,192 pending paths, it also switches to reconciliation to bound the queue.

At startup, the service tries to restore [index snapshots](../../../reme/components/index/snapshot.py). The full-text index also restores [Rust postings](../../../reme/components/index/keyword/snapshot.py). Snapshots save computation. Restoring the notes, tags and decisions still requires the source files. An index rebuild does not ask a model to process conversations again.

When an embedded application disables scheduling, the [query step](../../../reme/steps/index/search.py) reconciles only the required indexes before querying. A tag-only lookup checks just the tag index.

## What if a readable file is missing from results?

Check the service and index state, then compare the original file and the search scope.

```bash
reme health_check cli_json=true
reme shell cmd="cat remefs://project/mailer/tue.md"
reme search query=accepted path=remefs://project/mailer
```

In [`metadata.health.components`](../../../reme/steps/system/health_check.py), `is_started` indicates component startup and `index_ready` indicates a usable snapshot. The most recent edit can still be pending when both are true.

If you see `Index rebuilding`, retry when the relevant index is ready. If search succeeds but the project summary is empty, check whether `project/mailer/SUMMARY.md` exists. See the [search guide](../memory_search.md) for additional examples.
