---
name: reme
description: Use the ReMe CLI to find memories, read and change remefs:// files, process notes in batches, and transfer files. Use the corresponding MCP tools in tools-only sessions.
---

# Using ReMe

In the host terminal, check `reme health_check` and `reme help` first. The CLI uses HTTP by default. For a remote service add `host=… port=…`. Keep tokens in the `REME_API_TOKEN` environment variable.

```bash
reme shell cmd="cat remefs://project/mailer/meeting.md"
```

In a tools-only session call the granted `reme_shell` with `{"cmd":"cat remefs://project/mailer/meeting.md"}`. Map other CLI actions to the available tools using their JSON schemas. Never run `reme` inside ReMe Shell or change routes to bypass permissions.

Use full `remefs://` URIs for workspace paths, including patch headers. Copy returned URIs unchanged. Read known paths directly, use `rg` for exact text, `search` for topics or tags and Python for aggregates. Cite verified paths and line numbers.
In `file_system`, read and write `remefs://project/` and `remefs://resource/`. ReMe indexes Markdown under `project/`. The `default` preset also grants read and write access to `remefs://auto_memory/` and `remefs://global/`. Respect narrower grants on each call.

When you need the exact time or must check a deadline, run `reme shell cmd="date +%FT%T%z"` or call the authorized `reme_shell` with `{"cmd":"date +%FT%T%z"}`. The result uses the application time zone and includes the UTC offset. Use `date -u +%FT%TZ` for UTC. For past events, use the source timestamps.

## Common operations

| CLI example | Purpose |
| --- | --- |
| `reme search query="release" 'tags=["research"]' limit=5` | Filter notes by tag before searching their bodies for keywords |
| `reme list_tags path=remefs://project/mailer order_by=file_count order=desc page_size=10` | Discover common tags before filtering |
| `reme traverse path=remefs://project/mailer/meeting.md direction=backward depth=1` | Find notes that link to this one |
| `reme shell cmd="sed -n '1,3p' remefs://project/mailer/meeting.md"` | Read text, browse, search or append |
| `reme shell cmd="sed -i 's/pending/verified/g' remefs://project/mailer/meeting.md"` | Edit a writable file in place, with no stdout. Context Agent shells are read-only |
| `reme list_notes path=remefs://project/mailer` | List Markdown paths, names and summaries in one directory |
| `reme update_frontmatter path=remefs://project/mailer/meeting.md key=my_key value=my_value` | Set a custom front matter field and preserve the body |
| `reme apply_patch < changes.patch` | Create, overwrite, edit or delete UTF-8 files |
| `reme view_image path=remefs://project/mailer/board.png detail=high` | Inspect an image at `high` or `original` detail |
| `reme python code="print(reme.head('remefs://project/mailer/meeting.md', n=3).text)"` | Preview three lines or combine steps in a script |
| `reme list_context type=session limit=3` | Resume work from recently active sessions |
| `reme list_context type=global` | Check user preferences across projects |
| `reme list_context type=project project_name=mailer` | Check conventions and decisions for mailer |
| `reme manage_agent action=list_projects` | List project and working directory bindings |
| `reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'` | Bind the source working directory to mailer |
| `reme manage_agent action=get_task project_name=mailer` | Read the effective task for mailer and its source |
| `reme manage_agent action=list` | Check which agents are enabled or have pending input |
| `reme manage_agent action=get_task agent_name=auto-dream` | Read the effective task and its source |
| `reme manage_agent action=reset_task agent_name=auto-dream` | Delete the override and use the packaged task |
| `reme manage_reminder action=list` | List pending reminders for this recipient |
| `reme manage_reminder action=list notice_id=NOTICE_ID` | Check one reminder and its receipts by returned ID |
| `reme manage_reminder action=mark_read notice_id=NOTICE_ID` | Record agent handling. Check delivery and user reads separately |
| `reme help` | List visible operations by their raw names. `cmd:string*` marks a required string and `limit:integer=5` shows a default of 5 |
| `reme health_check` | Check component startup. On `unhealthy`, add `show_metadata=true` and look for `is_started=false` |
| `reme version` | Identify the version of the connected ReMe service |

- When resuming work, start with `type=session`. Pick a relevant `description` and open the returned `origin_path` with Shell if present. If project bindings are configured, add `project_name` to narrow the sessions.
- For `search`, `limit` counts files. Use `query` for body text. A subset of the terms can match. Set `context_lines=0` for matching lines only and omit `page`. Filter first with `tags`. Any tag matches by default, or use `tag_match=all` to require every tag. For tags alone, use `page` and omit `context_lines`.
- For a saved session citation, pass its `expected_generation` to Shell. Editing captured JSONL or its metadata can invalidate references and interrupt pending work. On `index_rebuilding`, read the sources and check `index_ready` via `reme health_check show_metadata=true`.
- The service schedules `refresh_indexes`, `reconcile_indexes`, `watch_codex`, `watch_claude`, `run_auto_memory`, `run_auto_dream` and `run_auto_project`. Only the active task uses `read_inbox`. Write only to its assigned directory.
- `*** Add File` can overwrite a file. Prefix each added line with `+`. Edit with `*** Update File` and delete with `*** Delete File`. Context Agent shells are read-only. Use `apply_patch` for the body and `update_frontmatter` for front matter.
- For `update_frontmatter`, get `reme.stat(path).version` in Python before reading the note and pass it as `expected_version`. On a version conflict, check the latest note and retry just the field with the new version. Choose your own top-level `key` and pass the complete JSON `value`. Arrays and objects are replaced in full.
- The HTTP CLI preserves Shell and Python exit codes. Use `cli_json=true` for the full response. Set `execution_timeout` for execution seconds and `timeout` for client wait time. Check `[Modified]` or `changed_paths` before retrying a failed write.

Use `agent_name=auto-project` for status and switches affecting the whole agent. For a single project's task, pass only `project_name`. After reading the task, use `reme manage_agent action=update_task project_name=mailer < task.md` to save the full text to `remefs://agents/auto-project/mailer/TASK.md`.

Pass directories in a `paths` array. Use `bind` to add, `replace` to replace all bindings and `unbind` to remove selected directories while preserving tasks and notes. Check `list_projects` before replacing bindings. With restricted workspace access, `list_projects` is the only available action of `manage_agent`.

The task template defines the complete user message. Keep the `reme_read_inbox()` instruction, the target file placeholder `{path}` and `{current_time}` when needed.

To change another agent's task, use `get_task` first. Preserve unrelated instructions and submit the full revised text with `reme manage_agent action=update_task agent_name=auto-dream < task.md` or pass it as `task` in the tool call. Changes apply next batch. A `source` of `default` follows package updates. A `source` of `workspace` uses `remefs://agents/<agent_name>/TASK.md` first. Use `reset_task` only when asked to restore defaults.

## Pass multiline text from Bash

Omit the body argument and quote the heredoc marker to preserve indentation and variables. For tool calls pass only the body as `patch`, `cmd` or `code`.

```bash
reme shell cmd="mkdir -p remefs://project/mailer"
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/plan.md
+# Plan
+TODO Publish docs
*** End Patch
PATCH

reme shell <<'EOF'
notes=remefs://project/mailer
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
EOF

reme python <<'PY'
for line in reme.iter_lines("remefs://project/mailer/plan.md"):
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/plan.md
@@
-TODO Publish docs
+DONE Publish docs
*** End Patch
PATCH
```

Use physical absolute paths on the CLI machine. Identical files are skipped. Set `overwrite=true` only for intentional replacements. Tools need a local `transfer_dir` grant. Network `/mcp` omits transfers.

```bash
reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md
reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"
```

## Shell quick reference

Run `reme shell cmd="rg --help"` for usage, options and an example. Each of the 44 entries below requires authorization. Each call starts fresh. Use `remefs://` paths. There is no `cd`, `pwd` or arbitrary host execution.
Use `|` to pipe, `<` to read, `>` to replace and `>>` to append. Pass `--` before arguments that can start with a dash. Use `rg` or `grep -r` recursively and `rg --hidden` for hidden directories.

| Task | Commands |
| --- | --- |
| Browse directories, find files, check size | `ls` `tree` `find` `stat` `du` |
| Extract a name or parent path | `basename` `dirname` |
| Create, copy, move, remove | `mkdir` `rmdir` `touch` `cp` `mv` `rm` |
| Read, number, or compare lines | `cat` `head` `tail` `nl` `diff` |
| Search, count, sort, deduplicate | `rg` `grep` `wc` `sort` `uniq` |
| Select columns, join lines, compare sorted lists | `cut` `paste` `comm` |
| Transform text, fields, and JSON | `tr` `sed` `awk` `jq` |
| Print, generate sequences, save a copy | `echo` `printf` `seq` `tee` |
| Encode, inspect hex, compute checksums | `base64` `xxd` `md5sum` `sha256sum` |
| Test conditions, pass arguments in batches | `test` `[ ... ]` `xargs` |
| Show the time or wait | `date` `sleep` |
| Run sandboxed Python | `python -c` |

**Which project notes mention open tasks?** Suppose `remefs://project/mailer/meeting.md` has these three lines and `remefs://project/mailer/sync.md` repeats the first one.

```text
TODO Lin Check API
TODO Zhou Update docs
TODO Lin Add tests
```

Use `rg` to find lines starting with `TODO ` in Markdown files. The `-n` flag includes line numbers and `head` limits the preview to five matches.

```bash
reme shell cmd="rg -n -g '*.md' '^TODO ' remefs://project/mailer | head -n 5"
```

## Python batch processing

The preloaded `reme` object runs in a fresh WASI sandbox without host files or network access. Use keywords after `*` and print only summaries.
For short text use `.text`, which raises on failure or truncation. Preview with `grep`, count all matches with `iter_grep`, read large files with `iter_lines` and walk directories with `iter_find`. Iterators fetch pages automatically. `page_size` bounds each batch. File and invocation limits still apply.

| Python method and defaults | Purpose and result |
| --- | --- |
| `reme.ls(path="remefs://", *, hidden=False)` | List entries one level deep |
| `reme.stat(path)` | Inspect `path`, `kind`, `size` and `version` |
| `reme.find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False)` | Find entries recursively. Filter by `file` or `directory` |
| `reme.grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, limit=100)` | Get `matches` and `truncated`. Each hit has `path`, `line`, `text` |
| `reme.iter_find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False, page_size=256)` | Yield matching entries one at a time |
| `reme.iter_grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, page_size=256)` | Yield hits with `path`, `line`, `text` |
| `reme.iter_lines(path, *, keepends=False, page_size=4096)` | Yield strings, optionally keeping line endings |
| `reme.cat(path, *, number=False)` | Read a file. Set `number=True` to number the lines |
| `reme.head(path, *, n=10)` | Read the first n lines |
| `reme.tail(path, *, n=10)` | Read the last n lines |
| `reme.sed(script, path=None, *, stdin=None, quiet=False, in_place=False)` | Filter one file or `stdin`. `reme.sed("2,4p", path, quiet=True).text` selects lines 2–4 and leaves the file intact. Use `in_place=True` to change a writable file |
| `reme.tee(path, *, stdin, append=False, create_only=False, expected_version=None)` | Save and echo text or bytes. Overwrite by default, append, create exclusively or check a version |
| `reme.view_image(path, detail="high")` | Get image data and dimensions. The tool also sends the image to the model |
| `reme.apply_patch(patch)` | Apply a patch and check `changed_paths` |
| `reme.read_bytes(path)` | Read raw `bytes` |
| `reme.write_bytes(path, data, *, mode="create", expected_version=None)` | Write `bytes` and get `changed_paths` and `version` |
| `reme.sort(*, stdin, unique=False, reverse=False, numeric=False)` | Sort text or bytes by line. Use `result.text` for text |
| `reme.mkdir(path, *, parents=False)` | Create a directory, optionally including parents |
| `reme.touch(path, *, create=True, atime=True, mtime=True)` | Create an empty file or update timestamps |
| `reme.cp(src, dst, *, recursive=False, overwrite=False)` | Copy a file. Use `recursive=True` for directories |
| `reme.mv(src, dst, *, overwrite=False)` | Move or rename |
| `reme.rm(path, *, recursive=False)` | Remove a file. Directories require `recursive=True` |

**How many distinct tasks does each person have?**

```python
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    _, owner, task = hit.text.strip().split(maxsplit=2)
    tasks.setdefault(owner, set()).add(task)

report = "\n".join(f"{name} {len(items)}" for name, items in sorted(tasks.items()))
print(report)
```

“Check API” appears twice. That leaves **three tasks**, two for Lin and one for Zhou. If the user asks to save the report, add `reme.tee("remefs://project/mailer/todo.md", stdin=report, create_only=True)` to the same script. Earlier writes can persist if a script fails. Check the files in `changed_paths` before retrying.

For concurrent edits, get `reme.stat(path).version` before reading. Save with `reme.tee(path, stdin=text, expected_version=version)`. On conflict, read again. A truncated echo can accompany a complete write.
