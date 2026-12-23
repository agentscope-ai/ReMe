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

![Rust ranks files matching accepted. Python checks the version and reads the matching line from Tuesday’s note.](../../figure/reme5/full_text.svg)

## From text to postings

The [source reader](../../../reme/components/index/source.py) separates YAML frontmatter and records the body offset. Only the body goes to the [Rust tokenizer](../../../rust/src/fulltext/tokenizer.rs). The default `regex` mode processes Han characters individually. The `jieba` mode segments runs of Han characters. Case normalization and stop words follow the tokenizer settings.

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

The [full-text component](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/bm25.py) sends Markdown bodies to Rust. An inverted index records which files contain each term, its frequency and the lines where it occurs. A query can start with matching files and skip a full scan.

1. **Narrow the scope.** The [search step](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/search.py) limits candidates by path and read access. A [tag filter](./tags.md) also checks tags and versions before ranking.
2. **Compare evidence.** For multiple terms, [Rust’s `RemeIndex`](https://github.com/agentscope-ai/ReMe/blob/main/rust/src/fulltext/search.rs) finds each file’s strongest window of lines (8 by default). Each distinct query term counts once per window, with more weight for rarer terms. The best window’s weighted coverage determines rank. The file’s BM25 score breaks ties using term frequency, rarity and document length.
3. **Keep the best candidates.** A bounded heap retains the strongest hits without sorting every matching document. Python checks source versions, skips stale hits, schedules a refresh and widens the candidate window if needed.

## Why read the file again?

`limit` controls the number of files returned. `context_lines` controls how many surrounding lines to include when [reading passages](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/lines.py). Set it to `1` to see the next task as well.

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=1
```

`context_lines` controls the excerpt size independently of the ranking window. Touching or overlapping excerpts merge, so `[start-end]` spans all displayed lines. To identify the actual matches, append `cli_json=true` to the CLI command and inspect `passages[].matched_lines` for each file in `metadata.results`. A file with `truncated=true` has omitted matches or shortened excerpts.

Adding a YAML header shifts the first line of the body. The index tracks this offset to report actual file line numbers. For a recent edit, use [Shell](../shell.md) to check the current contents directly.

Next, [add tags](./tags.md) to see how the same text can participate in different candidate sets.
