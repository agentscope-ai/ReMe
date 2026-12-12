# Memory Search

Each Markdown file with searchable body text is one BM25 document. Search uses `remefs://daily` and `remefs://digest` on the bound FileSystem by default. Each result contains one source URI, its version and its matching passages. Original line numbers start at 1 and include front matter and blank lines. Only body text is scored.

## Run a search

Start the service in one terminal.

```bash
reme start config=default
```

Search from another terminal.

```bash
reme search query="SQLite" limit=5 context_lines=2
reme search query="SQLite" context_lines=0
reme search query="release" start_date=2026-06-01 end_date=2026-06-30
reme search query="SQLite" 'tags=["research"]'
```

| Parameter | Meaning |
| --- | --- |
| `query` | Required search text |
| `limit` | Maximum files, default 5 |
| `context_lines` | Surrounding lines on each side, default 2. Use 0 for just the match |
| `min_score` | Minimum native BM25 score, default 0 |
| `start_date`, `end_date` | Inclusive bounds for dated source paths |
| `tags` | Match any requested tag. An unavailable tag index returns an error |

After authorization and date or tag filtering, a single-term query ranks files by whole-document BM25. For multi-term queries the first sorting key is the largest sum of distinct matching term IDFs in any eight consecutive lines. Ties use whole-document BM25, then URI. All files share corpus statistics. `min_score` filters the BM25 score. `context_lines` controls display only. Set `components.keyword_index.default.window_lines` to tune the ranking window without rebuilding the snapshot.

## Read a result

A search for `SQLite rollback` matches lines 6 and 7. With `context_lines=1`, the two intervals merge into lines 5 through 8. The scores and version below are illustrative.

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

Each selected file is read once and its source version is checked. Overlapping or touching ranges merge, while distant matches remain separate. Line and text limits retain the strongest evidence and set `truncated=true`. Changed sources re-enter the update queue. With a shared `tool_context_id`, only previously displayed matching lines of the same version are skipped. Use `reme reme_read path=remefs://daily/release.md start_line=5 end_line=8` to read this range.

## Refresh and rebuild

FileSystem writes, edits, moves and deletions enqueue affected source paths. The default CronJob checks the in-memory queue every five seconds. Local also watches external edits. Startup reconciliation compares source versions and recovers changes made while ReMe was offline.

```bash
reme reindex scope=bm25
```

Rebuild reads source files through the configured FileSystem. Local and SQLite use the same logical snapshot paths. The default manifest is `remefs://indexes/bm25/default/v1.bin`. Its sibling directory `v1.part/` holds content-addressed pages. An incremental commit replaces the touched buckets and publishes one manifest. If a source-backed snapshot is corrupt, search reports `index_rebuilding` until source recovery completes.

## Traverse return format

`TraverseStep` returns a readable summary of reached nodes and directed edges in `response.answer`. Node lines include
available frontmatter names and concise descriptions; an unindexed path is marked as lacking indexed frontmatter while noting
that the file may still exist on disk. When no edges are reached within the requested depth and direction, the answer
says so explicitly.

The complete structured `TraverseGraph` is available in `response.metadata.graph`. This changes the type of
`response.answer` from a graph dictionary to a string. Programmatic callers that parsed the old answer should migrate
to `response.metadata.graph` for seeds, direction, depth, nodes, and edges.
