---
name: reme-cli
description: Recover context across sessions and manage ReMe notes, files and reminders.
---

# Resume work with ReMe

Read only what the task needs. Go straight to a known path, use `list_context` to resume a session or project, and use `search` for keywords and tags.

## 1. Connect to ReMe

On first use or after a connection failure, run `reme health_check`. The default address is `127.0.0.1:2333`. For another service, pass its `host` and `port` with each command. Set `REME_API_TOKEN` if authentication is enabled.

```bash
reme health_check
reme health_check host=127.0.0.1 port=2444 cli_json=true
```

`healthy` means all components have started. Check `metadata.health.components` in the JSON response for component and index readiness. Use `reme help` to discover available jobs, `reme help python` or `reme help shell` for detailed methods, arguments and examples, and `reme version` for the server version. The `file_system` preset supports notes and memory queries. The `default` preset also provides Context Agent and reminder management.

Ordinary CLI output is convenient for reading and pipelines. Pass `cli_json=true` to ordinary jobs when checking `success`, `answer` or `metadata`. For Shell and Python, also check `exit_code`, `timed_out`, `truncated` and `changed_paths` in `metadata.reme_shell` or `metadata.reme_python`. An `rg` exit code of 1 means no match. After a failed or partial write, read the affected files before retrying.

## 2. Recover context with list_context

Select the relevant category first. With no arguments, all four categories are returned in independently paginated groups. Only accessible directories with a nonempty `SUMMARY.md` appear. Sessions are ordered by the last summary update.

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

`summary` is the body of `SUMMARY.md`. For details, pass `path` to `list_frontmatter` and choose relevant topics by filename, description and tags. Use `page=2` to paginate and `group_by=harness` to get session counts by source.

| Directory | Contents |
| --- | --- |
| `remefs://session/` | Summaries and topics by source and session ID |
| `remefs://plugin/` | Memory by plugin agent name |
| `remefs://global/` | Preferences and personal information |
| `remefs://project/` | Project notes, conventions and files |
| `remefs://resource/` | Captured conversations and attachments |

## 3. Find and read notes

Use returned `remefs://` paths in place of the examples. `list_frontmatter` accepts one Markdown file or a directory and returns `filename`, `path` and `frontmatter`. Read relevant note bodies with Shell.

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
reme shell cmd="cat remefs://project/mailer/tue.md"
reme shell cmd="nl -ba remefs://project/mailer/tue.md"
```

Search indexed Markdown by a distinctive error code, function or phrase. Results may match only some terms. Narrow by path or tags. The `tags` argument searches the indexed frontmatter field `memory_tags` by default.

```bash
reme search query="timeout" limit=5
reme search path=remefs://project/mailer 'tags=["mail","retry"]' query="mail accepted" context_lines=1
reme search path=remefs://project/mailer 'tags=["retry"]' page=1
```

`limit` counts files. `context_lines` keeps lines around each match. Tags match any value by default, or all with `tag_match=all`. With tags alone, paginate up to `total_pages`. Verify hits by path and line with Shell `sed -n`.

| Task | Command |
| --- | --- |
| Popular tags | `reme list_tags path=remefs://project/mailer order_by=file_count order=desc` |
| Incoming links | `reme traverse path=remefs://project/mailer/plan.md direction=backward depth=1` (use `direction=forward` for outgoing links) |

Search and context indexes update asynchronously. An empty result may mean changes have yet to be indexed. Read the known file or use `rg` to check exact text, regex, recent changes or unindexed files. For a keyword search, `cli_json=true` exposes `metadata.counts.returned`. If tags are missing, check `list_frontmatter`. Retry the index query after refresh or once a rebuilding index is ready.

For exact quotes, read the cited `ranges` at `resource_path` using Shell `sed -n` and pass the citation's `generation` as `expected_generation`. Report expired or inaccessible evidence.

## 4. Write and manage notes

Read existing records first. Save lasting preferences at the appropriate scope and project decisions in their project. For searchable notes, use a YAML frontmatter with a short `description` and a `memory_tags` array. Use relative Markdown links between notes.

`Add File` can overwrite the destination. Check that the new path is unused.

```bash
reme shell cmd="test -e remefs://project/mailer/retry.md && echo exists || echo absent"
```

If it returns `absent`, create the note and update the related record.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/retry.md
+---
+description: Retry verification after restart
+memory_tags: [mail, retry]
+---
+# Retry check
+TODO test retry with the same message ID
*** Update File: remefs://project/mailer/tue.md
@@
 TODO trace message 42
-TODO test retry with the same message ID
+See [retry check](retry.md).
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mailer/retry.md"
```

Start edit hunks with `@@`. Prefix unchanged lines with a space, deletions with `-` and additions (including blank lines) with `+`. Preserve indentation. To delete a verified draft, use `*** Delete File: remefs://project/mailer/draft.md` between patch markers. Send local patches with `reme apply_patch < changes.patch`. Edits run in order without rollback.

Change individual header fields with `update_frontmatter`. Pass a JSON array for the complete new tags and verify the stored header.

```bash
reme update_frontmatter path=remefs://project/mailer/retry.md key=memory_tags 'value=["mail","retry","restart"]'
reme update_frontmatter path=remefs://project/mailer/retry.md key=stage value=review
reme list_frontmatter path=remefs://project/mailer/retry.md
```

### File transfers

```bash
reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md
reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"
```

Use absolute physical local paths. Check `files_copied` and `files_skipped` in the receipt. An existing destination can be skipped. Pass `overwrite=true` only for intentional replacements. To inspect an image, download it and open the local copy with the agent's image viewer.

## 5. Shell and Python for complex work

Each Shell call starts at the ReMeFS root. Quote `cmd` to keep pipes and redirections inside ReMe. Check Linux command options with `reme shell cmd="rg --help"`.

```bash
reme shell cmd="rg -n 'message 42' remefs://project/mailer | head -n 5"
reme shell cmd="sed -n '1,5p' < remefs://project/mailer/tue.md"
```

| Task | Commands |
| --- | --- |
| Locate and inspect | `ls`, `tree`, `find`, `stat`, `du` |
| Read and compare | `cat`, `head`, `tail`, `sed`, `nl`, `diff` |
| Search | `rg` recursively, `rg -o` for matching parts, `grep` per file |
| Extract and count | `awk`, `cut`, `jq`, `wc`, `sort`, `uniq`, and `jq -s` to collect JSON values |
| Manage writable files | `mkdir`, `cp`, `mv`, `rm` |

Chain with `&&` on success or `||` on failure. End pipelines with `>` to overwrite or `>>` to append. Use `tee --create-only` when creating a file without replacing it. `cp` and `mv` require `--overwrite` to replace a destination. Quoted `<<'SH'` lets ReMe expand variables.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
out="$dir/todo-preview.txt"
if test -e "$out"; then
  echo "Already exists: $out"
elif echo 'TODO preview' | tee --create-only "$out"; then
  rg -n -g '*.md' '^TODO ' "$dir" | head -n 10 | tee -a "$out"
fi
SH
```

An explicit `rg -g '*.md'` or Python `glob='*.md'` may match hidden paths. Exclude them with `-g '!**/.*'` in Shell. In Python, select visible files using `reme.iter_find(..., kind="file", hidden=False)` or filter result paths. `jq '."503"'` accesses a numeric key and `jq -s 'length'` counts JSON values in JSONL.

When the Python Job is available, Shell can pass data directly to WASI `python -c`. Intermediate data uses the pipe budget and the final display uses the display budget.

```bash
reme shell <<'SH'
rg -o 'message [0-9]+' remefs://project/mailer | python -c 'import sys; from collections import Counter; print(Counter(line.strip() for line in sys.stdin))'
SH
```

### Python method reference

Use the built-in `reme` object in the WASI sandbox without host files or network. Run `reme help python` for the full method descriptions and arguments.

| Task | Methods |
| --- | --- |
| Locate and inspect | `reme.ls(path)`, `reme.stat(path)`, `reme.iter_find(path, name="*.md", kind="file")` |
| Read short text and bytes | `reme.cat(path).text`, `reme.head(path, n=10).text`, `reme.read_bytes(path)` |
| Large files and search | `reme.iter_lines(path)`, `reme.grep(pattern, path, limit=10)`, `reme.iter_grep(pattern, path)` |
| Safe creation | `reme.mkdir(path, parents=True)`, `reme.tee(path, stdin=text, create_only=True)` |
| Update existing files | Get `v = reme.stat(path).version`, read and edit, then `reme.tee(path, stdin=text, expected_version=v)` |

The echoed output of `reme.tee` may be truncated. Check `exit_code` and the file contents or size to verify the write. Count TODO lines or group repeated tasks by text.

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

Check `truncated` on `reme.grep` previews. For full scans, exhaust the automatically paginated `reme.iter_grep`, `reme.iter_lines` or `reme.iter_find`. Verify duplicates in context.

## 6. Retrieve and handle reminders

As the recipient, run `reme manage_reminder action=list` for pending items, urgent first. Listing leaves state unchanged.

| Goal | Arguments after `reme manage_reminder` |
| --- | --- |
| Handled or all | `action=list status=read` or `action=list status=all` |
| Check receipts | `action=list notice_id=NOTICE_ID` |
| Mark handled | `action=mark_read notice_id=NOTICE_ID` |

Use each returned `notice_id`. Combine related updates without losing decisions the user must make. Leave unverified or undelivered items pending. `read` tracks agent handling, `user_read_at` tracks user receipt.

## 7. Manage Context Agents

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
