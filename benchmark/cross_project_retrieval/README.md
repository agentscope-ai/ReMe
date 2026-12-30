# Does another project change which note comes first?

English · [简体中文](README_ZH.md)

From a [development checkout](../../CONTRIBUTING.md), run either command. Each prints JSON and
uses fresh temporary workspaces with only the `file-system` plugin. No models or downloads are needed.

```bash
python -m benchmark.cross_project_retrieval
python -m benchmark.cross_project_retrieval --backend sqlite
```

## What changes between runs?

The target project `alpha` has four settings. For example, line 2 of `database.md` says
`postgres port 5432`. Three other notes mention `database` without giving the port. The broad
query `database port` matches one term in each file. The specific query `postgres port` matches
both terms in the target. Cache, worker and gateway settings use the same pattern.

The baseline contains only these 16 files. The other conditions add 4 or 100 files in
`alpha-archive`, using the same filenames and number of words at each size. The files contain
unrelated words, the same facts, or the same settings with different numbers. The queries omit
the numbers so this measures lexical interference, without asking a model to resolve conflicts.

Each condition runs eight queries three ways. `path` passes the project URI to `search`.
`grant` limits the caller to that project. `workspace` leaves both filters off as a control.

## Read one row

Compare rows with the same scope and query type. Each row covers four queries.

- `ranks` gives the one-based file rank only when the expected path and original line match
  in `passages[].matched_lines`. A miss in the first five files is `null`.
- `hit_at_1` and `hit_at_5` are fractions of queries. `mrr_at_5` averages reciprocal ranks, with zero for misses.
- `stable_rank` is the fraction of baseline hits at the same rank. A lost hit counts as changed.
  Without baseline hits the value is `null`.
- `other_project_rate` counts the fraction of queries returning any file outside `alpha`.
  Sibling files are eligible in the workspace control.

The [ranking code](../../engine/src/fulltext/search.rs) uses corpus-wide term frequencies even
when candidates are restricted. A rank change alone says nothing about whether a sibling file
was returned. These synthetic cases provide a comparison, without setting quality thresholds for CI.
