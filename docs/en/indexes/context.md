# Context index

`search query=accepted` finds Tuesday’s server record. What did the team eventually decide about retries? `list_context` retrieves a decision that someone has already recorded. **A person or Context Agent writes the summary. The index locates it.** Queries require no model call.

![The directory identifies the session and the Markdown body supplies the summary](../../figure/reme5/context.svg)

## From two notes to one project decision

If you have only [created the two notes](../quick_start.md#notes), the following query returns an empty `project.items` even after you add tags and links.

```bash
reme list_context type=project project_name=mailer
```

If you already [saved a project summary](../quick_start.md#summary), inspect the result directly. Otherwise, create the summary in this demo workspace. `--create-only` prevents overwriting an existing file.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' |
  tee --create-only "$dir/SUMMARY.md"
SH
```

After the [refresh](./overview.md), repeat the query. This item in `project.items` connects the decision to its evidence.

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

The `path` field points to a directory. Resolve the relative `tue.md` link against it to [read the original record](../shell.md). A [backlink query](./links.md#traverse) on `tue.md` now also finds `SUMMARY.md` as a source.

## Which files qualify as summaries?

The [identity rules](../../../reme/schema/context.py) check for `SUMMARY.md` and derive the identity from the configured roots and directory depth. These examples use default names relative to `remefs://`.

| Scope | Example path | Fields derived from the directory |
| --- | --- | --- |
| Session | `session/codex/mail-42/SUMMARY.md` | `harness`, `session_id` |
| Project | `project/mailer/SUMMARY.md` | `project_name` |
| Global | `global/SUMMARY.md` | No additional fields |
| Plugin | `plugin/auto-finance/SUMMARY.md` | `agent_name` |

A file at `project/mailer/notes/SUMMARY.md` sits one level too deep to identify the `mailer` project. The [index](../../../reme/components/index/context/local.py) keeps version information even for empty files to speed up future checks. A visible summary must have text after trimming and no YAML frontmatter. Store tags and descriptions in topic notes beside the summary.

## How are results filtered and paged?

The [query step](../../../reme/steps/context/list_context.py) validates parameters and supplies the caller’s read scope. Each memory type is handled separately. Identity and access filters determine which sources need version checks. Deleted or stale summaries are skipped and queued for refresh.

- Sessions appear most recently modified first, with path as a tie breaker. Other types use path order.
- `group_by=harness` counts visible sessions before paging the harness groups. In this mode, `total` counts harnesses and `session_count` counts sessions per harness.
- `page` starts at 1. The default and maximum `limit` are both 20. Without `type`, each scope is paged separately.

Try these queries independently. Other scopes may be empty if you only created the mail project.

```bash
reme list_context type=session harness=codex limit=5
reme list_context group_by=harness
reme list_context type=global
reme list_context type=plugin agent_name=auto-finance
```

## Missing a result?

Check directory depth, frontmatter, read access and [index status](./overview.md). Both `file_system` and `default` query existing summaries. For automatic updates, [configure a model](../quick_start_context.md), then check [collection](../connector.md) and [processing progress](../context_agent.md).

Reading a summary requires no transcript or project binding lookup. A valid summary that remains in its directory can still appear after transcript cleanup or project unbinding. To explore related topics, pass the [returned directory](../context.md#list-context) to `list_frontmatter`.
