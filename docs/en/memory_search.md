# Keyword and tag search

Use `reme search` for indexed notes. The MCP tool is `reme_search` and the HTTP route is `/search`. The `file_system` preset searches readable daily notes and digests. The `default` and Studio presets also cover session handoffs, global notes and project records. BM25 builds its index from workspace files and requires at least one directory in `source_dirs`.

| Goal | CLI example | Result |
| --- | --- | --- |
| Find passages about SQLite | `reme search query=SQLite` | Passages ranked by relevance |
| Browse notes tagged research | `reme search 'tags=["research"]' page=1` | Files and tags sorted by path |
| Find SQLite in research notes | `reme search query=SQLite 'tags=["research"]'` | Tag filtering followed by keyword ranking |

## Choose parameters

Supply a nonempty query or at least one tag. A tag-only lookup uses just the tag index. For keyword queries, the built-in configuration selects BM25 through `components.keyword_index.default.backend`. For exact text or regex matches in unindexed files, use a command such as `reme shell cmd="rg -n SQLite remefs://project"`.

| Parameter | Usage |
| --- | --- |
| `query` | Search terms. The default index scores Markdown body text. Line numbers include front matter and blank lines |
| `tags`, `tag_match` | Tag array. The default `any` accepts one match. Use `all` to require every tag |
| `path` | Restrict the source scope, for example to `remefs://daily` |
| `limit` | Defaults to 5 files. Tag-only pages allow up to 1,000 files |
| `context_lines` | Keyword queries only. Defaults to 2 lines on each side. Set to 0 for matching lines alone |
| `page` | Tag-only queries, starting at 1 |

## Read a result

Keyword search returns source paths and passages in `answer` and structured hits in `metadata.results`. In this example, `SQLite rollback` matches lines 6 and 7. With `context_lines=1`, the adjacent passages merge into lines 5 through 8.

```json
{
  "path": "remefs://daily/release.md",
  "version": "source-v7",
  "score": 1.35,
  "coverage": 2.1,
  "passages": [
    {
      "start_line": 5,
      "end_line": 8,
      "matched_lines": [
        6,
        7
      ],
      "content": "Prepare\nSQLite release\nrollback steps\nVerify\n"
    }
  ],
  "truncated": false
}
```

Verify the source with `reme shell cmd="sed -n '5,8p' remefs://daily/release.md"`. A result that exceeds the display budget has `truncated=true`. For tag-only queries, `answer.items` contains the current page of files and tags, with totals in `total_files` and `total_pages`.

## Refresh and rebuild

Local, SQLite, SSH and SFTP share two internal Jobs. Each updates the BM25, tag and graph indexes in order. The `default` and Studio presets also update the overview index used by `list_context`.

- ReMe writes signal `index.changes`. The `refresh_indexes` Job batches writes for 0.25 seconds and also checks the queue every 30 seconds.
- The `reconcile_indexes` Job scans in the background at startup and daily at 03:00 in the application time zone to find added, modified and deleted notes. Edits made in an external editor or remote shell normally appear after the next scan.
- Configure `jobs.refresh_indexes.coalesce_seconds` and each Job’s `cron` in `default.yaml`. Disabling `reconcile_indexes` disables both startup and periodic scans.
- For an immediate scan, set `jobs.reconcile_indexes.enable_serve=true` when starting the service, then call `reme reconcile_indexes`. Both index Jobs are private by default.

Indexes with matching roots and permissions share one directory inventory per run. Header-only edits reuse body postings and links while updating evidence line numbers. A malformed `name` or `description` leaves independent valid fields available. A parse failure logs the affected path and the next scan retries that file. Combined searches require matching tag and keyword source versions.

Each index stores `head.bin` and `parts/` under its own directory. Changes to parser rules rebuild affected indexes from source files. Check readiness with `reme health_check show_metadata=true`.

Indexes update asynchronously after file changes. During a rebuild, `metadata.error.code` is `index_rebuilding`. Retry later or use the shell to read the sources directly.

Use `reme list_tags` to browse tags and `reme traverse` to follow file links. The traversal summary is in `answer`, with nodes and edges in `metadata.graph`.
