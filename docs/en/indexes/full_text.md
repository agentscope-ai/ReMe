# Full-text index

Did the server accept the message before the client timed out? Search for `accepted` in the [two sample notes](../quick_start.md#notes) to find Tuesday’s observation.

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=0
```

With the original notes, expect this output after the [index refresh](../memory_search.md#refresh).

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

![Rust ranks files matching accepted. Python checks the source bytes and reads the matching line from Tuesday’s note.](../../figure/reme5/full_text.svg)

## From text to postings

The [source reader](../../../reme/plugins/file_system/components/index/source.py) separates YAML frontmatter and records the body offset. Only the body goes to the [Rust tokenizer](../../../rust/src/fulltext/tokenizer.rs). The default `regex` mode processes Han characters individually. The `jieba` mode segments runs of Han characters. Case normalization and stop words follow the tokenizer settings.

Here is a small slice of the [inverted index](../../../rust/src/fulltext/index.rs) for the two original notes.

| Term | Monday, mon.md | Tuesday, tue.md |
| --- | --- | --- |
| `mail` | Line 1 | Line 1 |
| `accepted` | Absent | Line 1 |
| `retry` | Absent | Line 3 |

Both notes match `mail`. Add `accepted` and Tuesday covers both terms on one line. In the following query, `tue.md` should rank ahead of `mon.md`.

```bash
reme search 'query=mail accepted' path=remefs://project/mailer limit=2 context_lines=0
```

## How Rust ranks files

1. **Filter candidates.** The [search step](../../../reme/plugins/file_system/steps/search.py) restricts readable paths and checks that [tags](./tags.md) and text come from the same bytes when filtering by tag. The [full-text index](../../../reme/plugins/file_system/components/index/keyword/bm25.py) looks up candidates by term.
2. **Rank matches.** [Rust](../../../rust/src/fulltext/search.rs) scores term coverage over eight consecutive lines by default. Each term counts once per window, with higher weights for rarer terms. The best window in each file determines rank. Whole-file BM25 breaks ties using frequency, rarity and document length.
3. **Verify content.** Python verifies the full file hash using the same bytes it reads for the passage. If a file was replaced, even by one over the file size limit (8 MiB by default), search skips the stale hit, queues a refresh and looks for another match. Permission errors and exhausted read budgets still fail the search.

## Why read the file again?

`limit` controls the number of files returned. `context_lines` controls how many surrounding lines to include when [reading passages](../../../reme/plugins/file_system/components/index/keyword/lines.py). Set it to `1` to see the next task as well.

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=1
```

`context_lines` controls the excerpt size independently of the ranking window. Touching or overlapping excerpts merge, so `[start-end]` spans all displayed lines. To identify the actual matches, append `--json` to the CLI command and inspect `passages[].matched_lines` for each file in `metadata.results`. A file with `truncated=true` has omitted matches or shortened excerpts.

Adding a YAML header shifts the first line of the body. The index tracks this offset to report actual file line numbers. For a recent edit, use [Shell](../shell.md) to check the current contents directly.

Next, [add tags](./tags.md) to see how the same text can participate in different candidate sets.
