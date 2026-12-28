---
name: reme-cli
description: Recover context across sessions and manage ReMe notes, files and reminders.
---

# Resume work with ReMe

Read only what the task needs. Go straight to a known path, use `list_context` to resume a session or project, and use `search` for keywords and tags.

## 1. Connect to ReMe

Check connectivity on first use or after a failure. The default address is `127.0.0.1:2333`. For another service, use `--url` or set `REME_URL`. Set `REME_TOKEN` if authentication is enabled.

```bash
reme health_check
reme health_check --url http://127.0.0.1:2444 --json
```

Check `answer.ready` in the JSON response. Indexes may still be rebuilding. Use `reme help` to discover available jobs, `reme help name=python` or `reme help name=shell` for detailed methods, arguments and examples, and `reme version` for the server version. To start a local file service, run `reme start config=file_system` in another terminal. Session collection and reminders require the full service.

Ordinary CLI output is convenient for reading and pipelines. Pass `--json` to ordinary jobs when checking `success`, `answer` or `metadata`. For Shell and Python, also check `exit_code`, `timed_out`, `truncated` and `changed_paths` in `metadata.reme_shell` or `metadata.reme_python`. With `--json`, a CLI status of 1 reports a failed Job. Read the command status from its metadata. For `rg`, a command status of 1 means no match. After a failed or partial write, read the affected files before retrying.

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

Search and context indexes update asynchronously. An empty result may mean changes have yet to be indexed. Read the known file or use `rg` to check exact text, regex, recent changes or unindexed files. For a keyword search, `--json` exposes `metadata.counts.returned`. If tags are missing, check `list_frontmatter`. Retry the index query after refresh or once a rebuilding index is ready.

Read the current `ranges` at `resource_path` with Shell `sed -n`. Lines can shift. Verify the original source before quoting it and report inaccessible or unverifiable evidence.

## 4. Write and manage notes

Read existing records first. Save lasting preferences at the appropriate scope and project decisions in their project. For searchable notes, use a YAML frontmatter with a short `description` and a `memory_tags` array. Use relative Markdown links between notes.

`Add File` and `Move to` a new path require an unused destination. Match the current text for `Update File`.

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
| Locate and inspect | `ls`, `tree`, `find`, `stat`, `du`. `stat -c '%s %Y %n' FILE` prints bytes, modification time in seconds and path |
| Read and compare | `cat`, `head`, `tail`, `sed`, `nl`, `diff` |
| Search | `rg` recursively, `rg -o` for matching parts, `grep` per file |
| Inspect bytes and line endings | `od -c`, `xxd`, `base64` |
| Extract and count | `awk`, `cut`, `jq`, `wc`, `sort`, `uniq`, and `jq -s` to collect JSON values |
| Manage writable files | `mkdir`, `cp`, `mv`, `rm` |

Chain with `&&` on success or `||` on failure. Use `>` to overwrite or `>>` to append at the end of a pipeline or after `done` or `fi`. Use `set -C` for exclusive creation with `>` in this call. Reset with `set +C`. `cp` and `mv` overwrite regular files by default. A trailing `/` requires a directory. Quoted `<<'SH'` lets ReMe expand variables.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
out="$dir/todo-preview.txt"
if test -e "$out"; then
  echo "Already exists: $out"
else
  set -C && rg -n -g '*.md' '^TODO ' "$dir" | head -n 10 > "$out"
fi
SH
```

An explicit `rg -g '*.md'` may match hidden files. Exclude them with `-g '!**/.*'` in Shell or `"-g", "!**/.*"` in Python. `jq '."503"'` accesses a numeric key and `jq -s 'length'` counts JSON values in JSONL.

An enabled Python Job can also be reached through `python` and `python3` when Shell allows them. These examples assume WASI with `reme` preloaded. If ReMe warns of host execution, only run trusted code. Pass code with `-c` and pipe in data, or use `python3 - <<'PY'` with the closing `PY` on its own line for multiline code. Intermediate data uses the pipe budget and the final display uses the display budget.

```bash
reme shell <<'SH'
rg -o 'message [0-9]+' remefs://project/mailer | python -c 'import sys; from collections import Counter; print(Counter(line.strip() for line in sys.stdin))'
SH
```

### Python command reference

Inside WASI, use the preloaded `reme` object. Each method executes one authorized ReMe Shell command. Shell and Python share a command allowlist. Each step can narrow it. Use `print(sorted(vars(reme)))` to list the methods available in this script. Pass separate string arguments, including flags and numbers. Supply text or bytes via `stdin=`. Shell syntax, including pipes and path expansion, belongs in `reme shell`. Use `reme help name=python` or a command’s `--help` for details.

| Task | Command |
| --- | --- |
| List and find | `reme.ls(path).splitlines()`, `reme.find(root, "-type", "f", "-name", "*.md")` |
| Read text | `reme.cat(path).splitlines()`, `reme.head("-n", "1", path).rstrip()` |
| Search | `reme.grep("-n", pattern, path)`, `reme.rg("-g", "*.md", pattern, root)` |
| Check size | `reme.stat("-c", "%s", path)` returns the byte count |
| Replace or append | `reme.tee(path, stdin=text)` replaces, `reme.tee("-a", path, stdin=text)` appends. For exclusive creation use `set -C` and `>` in the outer shell |

For one file, `grep -c` prints `0` with status `1` on zero matches. Only `(result.error or {}).get('code') == 'not_found'` indicates a missing file. The result is a string containing standard output. Check `result.exit_code`, `result.stderr` and `result.truncated` on the original result before using `result.splitlines()`. A nonzero exit does not raise. For grep and rg, 1 means no match. Plain tee overwrites. Verify writes with the status and `changed_paths`. For large inputs, aggregate with `grep -c` or pipe to `python -c` within the pipe budget.

Find tasks mentioned in more than one note. `rg -0` separates the path from the text with a NUL character. A set of paths counts each note once even when a task occurs twice in it.

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
hits = reme.rg("-0", "-g", "*.md", "^TODO ", root)
if hits.exit_code not in (0, 1) or hits.truncated:
    raise RuntimeError(hits.stderr or "Incomplete search")

notes = defaultdict(set)
for row in hits.splitlines():
    path, task = row.split("\0", 1)
    notes[task.strip()].add(path)

for task, paths in sorted(notes.items()):
    if len(paths) > 1:
        print(task, *sorted(paths), sep="\n  ")
PY
```

## 6. Retrieve and handle reminders

As the recipient, run `reme reminder_inbox action=list` for pending items, urgent first. Listing leaves state unchanged.

| Goal | Arguments after `reme reminder_inbox` |
| --- | --- |
| Handled or all | `action=list status=read` or `action=list status=all` |
| Check receipts | `action=list notice_id=NOTICE_ID` |
| Mark handled | `action=mark_read notice_id=NOTICE_ID` |

Use each returned `notice_id`. Combine related updates without losing decisions the user must make. Leave unverified or undelivered items pending. `read` tracks agent handling, `user_read_at` tracks user receipt.

## 7. Manage Context Agents

`reme manage_agent action=list` shows which agents are enabled, running or have pending inputs.

| Goal | Arguments after `reme manage_agent` |
| --- | --- |
| Resume pending work | `action=enable agent_name=auto-dream` |
| Disable and cancel current run | `action=disable agent_name=auto-dream` |
| Read active task and source | `action=get_task agent_name=auto-dream` |
| Replace entire template | `action=update_task agent_name=auto-dream < task.md` |
| Restore built-in task | `action=reset_task agent_name=auto-dream` |

Use absolute source-machine directories in `paths` when binding a project. Check `reme manage_project action=list project_name=mailer` for a binding before reading the template with `reme manage_project action=get_task project_name=mailer`. The same command accepts `update_task` or `reset_task`. Read before editing. Optional `TASK.md` replaces the entire default task. Use `{memory_dir}` for the directory and `{path}` for the summary.

| Goal | Arguments after `reme manage_project` |
| --- | --- |
| Inspect bindings | `action=list` |
| Add directory, creating project if needed | `action=bind project_name=mailer 'paths=["/work/mailer"]'` |
| Replace all bindings | `action=replace project_name=mailer 'paths=["/work/mailer","/work/review"]'` |
| Remove one binding | `action=unbind project_name=mailer 'paths=["/work/review"]'` |
