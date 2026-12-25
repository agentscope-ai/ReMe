# Query summaries

<a id="query-context"></a>`reme list_context` reads saved `SUMMARY.md` files. For the next step in a conversation, check its session summary. For the agreed retry count, check the project summary. To verify the evidence, [search the notes](./memory_search.md).

## Retrieve a summary from the examples {#examples}

Choose the exercise you completed. Connect to the service and workspace you used for it.

::: code-group

```bash [README · Session]
reme list_context type=session harness=demo session_id=mail-42
```

```bash [Quick start · Project]
reme list_context type=project project_name=mailer
```

:::

The [README](../../README.md) saves two tasks in `session/demo/mail-42/SUMMARY.md`. Look in `session.items`. [Explore memory](./quick_start.md#summary) saves the retry decision in `project/mailer/SUMMARY.md`. Look in `project.items`. If you tried only one example, the other category may be empty.

## Start with three recent sessions {#recent}

Both `file_system` and `default` read saved summaries without calling a model. To find a recent conversation, start with the three latest summaries.

```bash
reme list_context type=session limit=3
```

Look at `session.items`. The **most recently updated summary** comes first. It could describe an older conversation processed today. Keep `harness` and `session_id` for direct lookup.

## Choose parameters by task {#list-context}

The CLI and MCP `reme_list_context` use the same arguments. Without filters, global, session, project and plugin memories each have their own page. Only accessible, nonempty summaries appear.

| Question | Arguments |
| --- | --- |
| Which preferences apply across projects? | `{"type":"global"}` |
| Which five Codex summaries changed most recently? | `{"type":"session","harness":"codex","limit":5}` |
| Where did session mail-42 leave off? | `{"harness":"codex","session_id":"mail-42"}` |
| How many sessions have summaries per source? | `{"group_by":"harness"}` |
| What decisions apply to mailer? | `{"type":"project","project_name":"mailer"}` |
| What changes has the finance plugin recorded? | `{"type":"plugin","agent_name":"auto-finance"}` |

`harness`, `session_id` and `group_by` imply a session query. Use `project_name` only with `type=project` and `agent_name` only with `type=plugin`. Identifiers match exactly. Use [search](./memory_search.md) for words or phrases in notes.

<a id="evidence"></a>

## Follow a summary to its evidence

Here `mail-42` is an example session ID. Copy your actual ID from the previous result and use the directory and file names you find. A session ID is independent of the message ID in a mail system.

For example, `reme list_context harness=codex session_id=mail-42` might return this entry in `session.items`.

```json
{
  "harness": "codex",
  "session_id": "mail-42",
  "path": "remefs://session/codex/mail-42",
  "summary": "Reuse request IDs on automatic retries. Deduplication works within one process. Restarts remain untested. See [[./retry-checks.md|test conditions]]."
}
```

`summary` is the Markdown body of `SUMMARY.md`. Use the directory `path` to browse topic descriptions and tags, then open the relevant note.

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
reme shell cmd="cat remefs://session/codex/mail-42/retry-checks.md"
```

To verify a transcript excerpt, read the cited `resource_path` and `ranges` and pass its `generation` to [Shell](./shell.md) as `expected_generation`. Flag any evidence that has expired or falls outside your access scope.

Suppose the note cites lines 8–10 of `mail-42/messages.jsonl` at generation `g1`. Replace the path, line numbers and generation together with the values from your note.

```bash
reme shell expected_generation=g1 \
  cmd="sed -n '8,10p' remefs://resource/codex/mail-42/messages.jsonl"
```

Line numbers refer to ReMe’s captured copy. Specify one session file per call. `source_expired` means the citation expired or the source changed. Keep the generation check. Today’s line 8 may describe a different event. Check the original log if authorized, or state that only the note remains available.

## Counts and pagination

`group_by=harness` returns `harness` and `session_count`, with `session.total` counting sources. Omit grouping to list sessions by the last summary update, newest first. The default `limit` is 20, with values from 1 to 20. Pages start at 1. Keep filters and `limit` unchanged between pages. Each category includes `total_pages` and the current `range`.

```bash
reme list_context group_by=harness
reme list_context harness=codex limit=5 page=2
```

With 12 Codex summaries and three Claude Code summaries, grouping yields `session.total` of 2. Filtering to Codex at five items per page gives three pages. Page two contains items 6 through 10.

## What if the result is empty? {#empty}

| Symptom | Next check |
| --- | --- |
| A new turn is missing | [Check capture](./connector.md#check) and confirm the turn finished. Logs, notes and summaries can appear at different times. |
| Files exist without a result | Check the [directory layout](./indexes/context.md). `SUMMARY.md` needs a nonempty body and no YAML frontmatter. For topic notes try `reme search query=retry path=remefs://project/mailer`. |
| A filter hides results | Remove filters, start at page one and copy the exact identifiers, such as `claude_code`. Check access and [index refresh](./memory_search.md#refresh). |

## Optional project mapping

Session queries work without bindings. To combine decisions across repos, see [Bind project directories](./project_memory.md). For a bound project without a summary, [check processing](./project_memory.md#verify).

See the [query implementation](../../reme/steps/context/list_context.py), [generation checks](../../reme/components/connector/harness/sessions.py) and [Shell reader](../../reme/steps/file_system/execution.py).
