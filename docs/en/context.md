# Share context across sessions

To resume work with the `default` preset, start with `reme list_context type=session limit=3`. Recent sessions are available without project setup. Go directly to `global` for lasting preferences or `project` for project conventions.

## Choose parameters by task {#list-context}

Each row shows the arguments for one `reme_list_context` call. The CLI uses the same parameter names, for example `reme list_context type=session harness=codex limit=5`.

| Question | Arguments | Where to look |
| --- | --- | --- |
| How do I resume earlier work? | `{"type":"session","limit":3}` | Scan summaries in `session.items` |
| Where did I leave off? | `{"type":"session","limit":1}` | Most recently active session |
| Which Codex sessions were active recently? | `{"type":"session","harness":"codex","limit":5}` | Latest five sessions from this source |
| Which sources have the session ID `mail-42`? | `{"type":"session","session_id":"mail-42"}` | Each session’s `harness` |
| Which session is `mail-42` in Codex? | `{"type":"session","harness":"codex","session_id":"mail-42"}` | At most one session |
| Which preferences apply across projects? | `{"type":"global"}` | `global.items` |
| Which projects have overviews? | `{"type":"project"}` | `project.items` |
| What conventions and decisions apply to mailer? | `{"type":"project","project_name":"mailer"}` | `project.items` |
| What happened recently in mailer? | `{"type":"session","project_name":"mailer","limit":5}` | `session.items` |
| Which Codex sessions touched mailer recently? | `{"type":"session","project_name":"mailer","harness":"codex","limit":5}` | Sessions matching both filters |
| How many mailer sessions came from each source? | `{"type":"session","project_name":"mailer","group_by":"harness"}` | Each source’s `session_count` |

**Filtering sessions by project requires a working directory mapping.** A new workspace has no bindings. Check them with `reme manage_agent action=list_projects`. Pair `project_name` with `type=session` for linked sessions or `type=project` for the project overview.

- With `{}` or just `limit` and `page`, each category has its own page. The default `limit` is 20 rows per category and accepts values from 1 to 20. Pages start at 1.
- `type=global` accepts only pagination options. `type=project` also accepts `project_name`. The session filters `harness`, `session_id` and `group_by` imply `type=session`.
- Source, session ID and project name are exact matches. All filters must match. For words or phrases in notes, use [`search`](./indexes/full_text.md).

## Open a full overview

For example, `reme list_context type=session harness=codex session_id=mail-42` might return this entry in `session.items`.

```json
{
  "description": "Found the cause of duplicate delivery. The fix still needs verification.",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42",
  "working_directories": ["/work/mailer"],
  "project_names": ["mailer"]
}
```

Read `description` first. If the session is relevant, open the returned `origin_path` with Shell, for example `reme shell cmd="cat remefs://auto_memory/codex/mail-42/OVERVIEW.md"`. A null `origin_path` can mean that activity was recorded before a summary was ready. Keep the session ID and check again later.

## Count sessions and page through results

Suppose mailer has six Codex sessions and one Claude Code session. When grouped by source, `session.total` is 2 because there are two sources. The two rows in `session.items` have `session_count` values of 6 and 1. Omit `group_by` to list individual sessions.

```bash
reme list_context type=session project_name=mailer group_by=harness
reme list_context type=session project_name=mailer harness=codex limit=5
reme list_context type=session project_name=mailer harness=codex limit=5 page=2
```

The last two calls both return `session.total` of 6 and `total_pages` of 2. The first page covers `range` `[1,5]` and the second covers `[6,6]`. Continue only while `page` is below `total_pages` for the category you need.

## Verify an overview

Find the decision in the project overview and its evidence in the session overview. `list_context` does not return transcript text. To verify an excerpt, read the `resource_path` and `ranges` from the saved citation and pass its `generation` to Shell as [`expected_generation`](./file_system.md). State when a source is outside your access scope.

## Optional project mapping

With the `default` service running, use `bind` with an absolute working directory from the source machine’s session logs. The first binding creates the project mapping. Repeating the same binding has no effect. Binding a directory grants no access to its files.

Use a single Windows-compatible directory name of at most 255 UTF-8 bytes. Avoid reserved names such as `CON` or `NUL.txt` and trailing spaces or periods. ReMe preserves the original spelling and checks for conflicts after Unicode normalization and case folding. Once you bind `Mailer`, use that spelling when adding more directories.

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'
reme manage_agent action=bind project_name=admin paths='["/work/mailer/admin"]'
reme manage_agent action=list_projects
reme list_context type=session project_name=mailer limit=5
```

Always pass a nonempty `paths` array, even for a single directory. Use `bind` to add directories, `replace` to replace all bindings for an existing project, and `unbind` to remove only the specified directories. Check which directories to keep before replacing them. An invalid entry cancels the entire change.

```bash
reme manage_agent action=list_projects project_name=mailer
reme manage_agent action=replace project_name=mailer paths='["/work/mailer","/work/mailer-review"]'
reme manage_agent action=unbind project_name=mailer paths='["/work/mailer-review"]'
```

ReMe saves bindings in the `projects` field of `remefs://agents/auto-project/agent.json`. Existing session queries reflect changes immediately. `auto-project` uses the new mapping from its next batch. Removing the last binding preserves the project's notes and [custom task](./context_agent.md#project-task). With restricted workspace access, only `list_projects` is available and shows visible projects.

The deepest matching root wins. A session in `/work/mailer/src` belongs to `mailer`, while one in `/work/mailer/admin/src` belongs to `admin`. Session results omit `working_directories` when no directory is known and `project_names` when no project matches.

Read the build command from the selected project overview and shared preferences such as the reply language from the global overview. The `project_name` filter applies only to that `list_context` call. To search the mailer notes for build instructions, run `reme search query=build path=remefs://project/mailer`.

If a project appears without an overview, inspect the logged working directory, [collection start position](./connector.md), agent status and index refresh. For manually written notes use `reme search`.
