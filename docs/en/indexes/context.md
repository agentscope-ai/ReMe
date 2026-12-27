# Context index

`search` finds Tuesday’s test record. For the team’s retry decision, `list_context` reads the summary saved by a person or agent. The query requires no model call.

![The directory identifies the session and the Markdown body supplies the summary](../../figure/reme5/context.svg)

## From two notes to one project decision

With only the [two notes](../quick_start.md#notes), `project.items` is empty. [Save the project summary](../quick_start.md#summary), wait for the [refresh](./overview.md) and repeat the query. If the summary already exists, query it directly.

```bash
reme list_context type=project project_name=mailer
```

The returned item contains the directory and summary body.

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

The `path` field points to a directory. Resolve the relative `tue.md` link against it to [read the original record](../shell.md). A [backlink query](./links.md#traverse) on `tue.md` now also finds `SUMMARY.md` as a source.

## Which files qualify as summaries?

The [identity rules](../../../reme/plugins/file_system/documents/summary.py) check for `SUMMARY.md` and derive the identity from the configured roots and directory depth. These examples use default names relative to `remefs://`.

| Scope | Example path | Fields derived from the directory |
| --- | --- | --- |
| Session | `session/codex/mail-42/SUMMARY.md` | `harness`, `session_id` |
| Project | `project/mailer/SUMMARY.md` | `project_name` |
| Global | `global/SUMMARY.md` | No additional fields |
| Plugin | `plugin/auto-finance/SUMMARY.md` | `agent_name` |

A file at `project/mailer/notes/SUMMARY.md` sits one level too deep to identify the `mailer` project. The [index](../../../reme/plugins/file_system/components/index/context/local.py) keeps the source hash even for empty files to speed up future checks. A visible summary must have text after trimming and no YAML frontmatter. Store tags and descriptions in topic notes beside the summary.

## How are results filtered and paged?

The [query step](../../../reme/plugins/file_system/steps/list_context.py) checks parameters and read access. The [index](../../../reme/plugins/file_system/components/index/context/local.py) checks each source using a reliable token or its content hash, skips deleted or changed summaries and queues a refresh.

- Sessions appear most recently modified first, with path as a tie breaker. Other types use path order.
- `group_by=harness` counts visible sessions before paging the harness groups. In this mode, `total` counts harnesses and `session_count` counts sessions per harness.
- `page` starts at 1. The default and maximum `limit` are both 20. Without `type`, each scope is paged separately.

For queries by source, project or plugin, see [Look up summaries](../context.md#list-context).

## Missing a result?

Check directory depth, header, access and [index status](../memory_search.md#refresh). For automatic summaries, also check [capture](../connector.md#check) and [agent status](../manage_agent.md#status).

Reading a summary requires no transcript or project binding lookup. A valid summary that remains in its directory can still appear after transcript cleanup or project unbinding. To explore related topics, pass the [returned directory](../context.md#list-context) to `list_frontmatter`.
