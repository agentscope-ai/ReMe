# Local performance checks

Run from the repository root with ReMe and the engine pinned in `pyproject.toml`.
No model or running service is required. Redirect stdout to save JSON.

```bash
python -m benchmark.performance.file_system --files 1000 --mib 1 4
python -m benchmark.performance.search update --sizes 20 80 --repeats 9
python -m benchmark.performance.search filter --sizes 20000 100000 --repeats 7
```

- `file_system` prints one JSON object per backend (local and SQLite) with traversal time, stat calls, one-byte append time and peak Python allocations.
- `update` compares a single BM25 update with rebuilding the index and checks that hits and scores agree.
- `filter` compares native filtering with filtering a complete ranking in Python and checks the top ten hits.

## Search quality

Compare line, file and positional ranking by file hit rate, evidence recall at five and median/p95 latency.
Supply Markdown under `daily/` or `digest/` and one JSONL record per query with a relative path and one-based source lines.
Omit the JSONL argument to sample queries from a varied corpus.

```bash
workspace=$(mktemp -d)
mkdir -p "$workspace/daily"
printf '# Release\nSQLite rollback plan\n' > "$workspace/daily/release.md"
echo '{"query":"SQLite rollback","path":"daily/release.md","lines":[2]}' > "$workspace/queries.jsonl"
python -m benchmark.performance.search quality "$workspace" "$workspace/queries.jsonl" --windows 4 8 16
```
