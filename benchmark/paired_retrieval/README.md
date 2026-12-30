# Does the first result change when the question changes?

[简体中文](README_ZH.md)

A budget changes from 3000 to 2000 USD. Both notes can be in the top five even when
the first result is wrong for “current travel budget” or “previous travel budget”.
This offline check uses the `search` Job to ask both questions against the same notes.

Run from the repository root with [ReMe installed](../../CONTRIBUTING.md#set-up-a-checkout).

```bash
python -m benchmark.paired_retrieval
python -m benchmark.paired_retrieval --backend sqlite
```

Each run creates 12 temporary histories using only the file-system plugin.
For a budget, meeting time and delivery address, vary which note repeats the topic
and which filename sorts first. Each history has two dated notes and five distractors.
Run the pair again with the matching month in each query as a lexical control.
The month supplies an extra search clue. Neither query includes the expected value.

All seven notes match at least one topic word. The five distractors each match
only one. Neither “current” nor “previous” appears in the notes, so a keyword
search can return the same order for both questions.

The two conditions report counts separately. Evidence requires the correct file
and a match on the fact line. A missing result stays in the denominator.

- Of `queries`, `target_at_5` counts retrieval of the requested version and `target_first` counts first hits.
- `previous_first` and `current_first` split first hits by question, each out of `pairs`.
- Of `both_at_5` queries that retrieved both versions, `target_before_other` counts correct relative order.
- Of `pairs`, `pairs_both_first` counts histories where **both** questions ranked their own evidence first.

This diagnostic measures retrieval order on synthetic notes. It makes no model calls
and does not score answers or replace the workflow and permission checks.
