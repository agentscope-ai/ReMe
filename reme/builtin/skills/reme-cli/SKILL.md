---
name: reme-cli
description: Recover context across sessions and manage ReMe notes, files and reminders.
---

# Resume work with ReMe

Read only what the task needs. Go straight to a known path or use `reme search` for keywords.

## 1. Recover context with list_context

With no arguments, browse global, session, project and plugin memories. Only accessible directories with a nonempty summary appear. Sessions are ordered by the last summary update.

```bash
reme list_context type=global
reme list_context type=session limit=5
reme list_context harness=codex session_id=mail-42
reme list_context type=project project_name=mailer
reme list_context type=plugin agent_name=auto-finance
```

A sample entry from `session.items` follows.

```json
{
  "harness": "codex",
  "session_id": "mail-42",
  "summary": "Automatic retries reuse the request ID. Deduplication after restart is unverified.",
  "path": "remefs://session/codex/mail-42"
}
```

`summary` is the body of `SUMMARY.md`. For details, pass `path` to `list_frontmatter` and choose a topic by filename, description and tags.

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
```

Each group paginates independently. Use `page=2` for the next page. `reme list_context group_by=harness` returns `harness` and `session_count` per source. Use `project_name` only for projects and `agent_name` only for plugins.

## 2. Work in ReMeFS

Use returned `remefs://` paths in place of the examples. With only the `file_system` preset, work within authorized project and resource paths.

| Directory | Contents |
| --- | --- |
| `remefs://session/` | Summaries and topics by source and session ID |
| `remefs://plugin/` | Memory by plugin agent name |
| `remefs://global/` | Preferences and personal information |
| `remefs://project/` | Project notes, conventions and files |
| `remefs://resource/` | Captured conversations and attachments |

### Shell for file operations

Each call starts at the ReMeFS root. Quote `cmd` to keep pipes and redirections inside ReMe. Check Linux command options with `reme shell cmd="rg --help"`.

```bash
reme shell cmd="rg -n 'message 42' remefs://project/mailer | head -n 5"
reme shell cmd="sed -n '1,5p' < remefs://project/mailer/tue.md"
```

| Task | Commands |
| --- | --- |
| Locate and inspect | `ls`, `tree`, `find`, `stat`, `du` |
| Read and compare | `cat`, `head`, `tail`, `sed`, `nl`, `diff` |
| Search | `rg` recursively, `grep` per file |
| Extract and count | `awk`, `cut`, `jq`, `wc`, `sort`, `uniq` |
| Manage writable files | `mkdir`, `cp`, `mv`, `rm` |

Chain with `&&` on success or `||` on failure. End pipelines with `>` to overwrite or `>>` to append. Quoted `<<'SH'` lets ReMe expand variables.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
out="$dir/todo-preview.txt"
if test -f "$out"; then
  echo "Already exists: $out"
else
  echo 'TODO preview' > "$out"
  rg -n -g '*.md' '^TODO ' "$dir" | head -n 10 >> "$out"
  cat "$out"
fi
SH
```

For exact quotes, read the cited `ranges` at `resource_path` with `expected_generation` set to the citation’s `generation`. Report expired or inaccessible evidence.

### Python CodeAct for cross-file analysis

Use the built-in `reme` object in a WASI sandbox without host files or network. Count TODO lines or group repeated tasks by text.

```bash
reme python code="print(sum(1 for _ in reme.iter_grep('^TODO ', 'remefs://project/mailer', glob='*.md')))"

reme python <<'PY'
locations = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    locations.setdefault(hit.text.strip(), []).append((hit.path, hit.line))
for task, sources in locations.items():
    if len(sources) > 1:
        print(task, sources)
PY
```

Check `truncated` on `reme.grep` previews. For totals, exhaust the automatically paginated `reme.iter_grep`, `reme.iter_lines` or `reme.iter_find`. Verify duplicates in context.

### Create, edit and delete UTF-8 files with apply_patch

Read existing records first. Save preferences at the appropriate scope and decisions in their project. Check that new paths are unused because `Add File` can overwrite.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/retry.md
+# Retry check
+TODO test retry with the same message ID
*** Update File: remefs://project/mailer/tue.md
@@
 TODO trace message 42
-TODO test retry with the same message ID
+See [retry check](retry.md).
*** End Patch
PATCH
```

Start changes with `@@`. Prefix context with a space, deletions with `-` and additions (even blank lines) with `+`. Keep indentation after the prefix.

To delete a verified draft, use `*** Delete File: remefs://project/mailer/draft.md` alone between the patch markers. Send local patches with `reme apply_patch < changes.patch`.

Edits run in order without rollback. Verify files and retry only unfinished edits.

### Other file operations

| Task | Command |
| --- | --- |
| Inspect an image | `reme view_image path=remefs://project/mailer/board.png` |
| Upload | `reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md` |
| Download | `reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"` |
| Browse one directory’s headers | `reme list_frontmatter path=remefs://project/mailer` |
| Set one field | `reme update_frontmatter path=remefs://project/mailer/plan.md key=stage value=review` |

Use absolute physical local paths. Pass `overwrite=true` only for intentional replacements.

## 3. Find indexed notes with search

Search Markdown by distinctive error code, function or phrase. Results may match only some terms. Use Shell `rg` for exact text, regex, unindexed files or during index rebuilds.

```bash
reme search query="timeout" limit=5
reme search path=remefs://project/mailer 'tags=["mail","retry"]' query="mail accepted" context_lines=1
```

`limit` counts files. `context_lines` adds lines on each side. Tags filter first (any match by default, `tag_match=all` for all). For tag-only pagination, omit `query` and set `page`. Verify hits by path and line with Shell `sed -n`.

| Task | Command |
| --- | --- |
| Popular tags | `reme list_tags path=remefs://project/mailer order_by=file_count order=desc` |
| Incoming links | `reme traverse path=remefs://project/mailer/plan.md direction=backward depth=1` (use `direction=forward` for outgoing links) |

## 4. Retrieve and handle reminders

As the recipient, run `reme manage_reminder action=list` for pending items, urgent first. Listing leaves state unchanged.

| Goal | Arguments after `reme manage_reminder` |
| --- | --- |
| Handled or all | `action=list status=read` or `action=list status=all` |
| Check receipts | `action=list notice_id=NOTICE_ID` |
| Mark handled | `action=mark_read notice_id=NOTICE_ID` |

Use each returned `notice_id`. Combine related updates without losing decisions the user must make. Leave unverified or undelivered items pending. `read` tracks agent handling, `user_read_at` tracks user receipt.

## 5. Manage Context Agents

`reme manage_agent action=list` shows which agents are enabled, running or have pending inputs. Use absolute source-machine directories in `paths`.

| Goal | Arguments after `reme manage_agent` |
| --- | --- |
| Resume pending work | `action=enable agent_name=auto-dream` |
| Disable and cancel current run | `action=disable agent_name=auto-dream` |
| Inspect bindings (only action with restricted access) | `action=list_projects` |
| Add directory, creating project if needed | `action=bind project_name=mailer 'paths=["/work/mailer"]'` |
| Replace all bindings | `action=replace project_name=mailer 'paths=["/work/mailer","/work/review"]'` |
| Remove one binding | `action=unbind project_name=mailer 'paths=["/work/review"]'` |
| Read active task and source | `action=get_task agent_name=auto-dream` |
| Replace entire template | `action=update_task agent_name=auto-dream < task.md` |
| Restore built-in task | `action=reset_task agent_name=auto-dream` |

For a bound project, use `project_name=mailer` instead of `agent_name=auto-dream` in the last three rows. Read before editing. Optional `TASK.md` replaces the entire default task. Use `{memory_dir}` for the directory and `{path}` for the summary.

## 6. System tools

| Task | Command |
| --- | --- |
| Startup and index readiness | `reme health_check cli_json=true` |
| Operations, arguments and defaults | `reme help` |
| Service version | `reme version` |

For remote access, pass `host=… port=…` and set `REME_API_TOKEN` in the environment.
