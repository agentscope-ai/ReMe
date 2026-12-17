---
name: reme
description: Use the ReMe CLI to find memories, read and change remefs:// files, process notes in batches, and transfer files. Use the corresponding MCP tools in tools-only sessions.
---

# Using ReMe

## The ReMe file system

ReMe stores memories as files under `remefs://`. Use `reme shell` to read and search them, and `reme apply_patch` to change text. In Python, `reme.cat(path).text` accesses the same files. ReMe can rebuild indexes from these files.

| Directory | Example contents | File access in `file_system` | Indexed files |
| --- | --- | --- | --- |
| `remefs://daily/` | Daily logs and meeting notes | Read and write | Markdown |
| `remefs://digest/` | Summaries and decisions | Read and write | Markdown |
| `remefs://project/` | Project files and drafts | Read and write | None |
| `remefs://resource/` | Uploaded attachments and screenshots | Read, upload and download | None |

The default storage uses local files. A database backend uses the same workspace paths. Never translate a `remefs://` URI into a host path. The service may run on another machine. Use host tools for local files and `upload` or `download` to copy files between the host and the workspace.

Choose by the clue you have. **Known path** leads to a direct read. **Topic or tag** leads to indexed search. **Exact words or patterns** lead to the shell. Use Python to deduplicate, count, or combine records. Cite verified paths and line numbers when reporting findings.

## Start with the CLI

In an authorized host terminal, run `reme health_check` and `reme help`. The CLI connects to the running ReMe service over HTTP by default. No MCP setup is required. Add `host=… port=…` for a remote service. Keep tokens in the `REME_API_TOKEN` environment variable, out of commands and replies.

```bash
reme shell cmd="cat remefs://daily/meeting.md"
```

In a tools-only session, use the granted equivalent. This example calls `reme_shell` with `{"cmd":"cat remefs://daily/meeting.md"}`. In general, `reme <action>` maps to `reme_<action>` with JSON arguments matching the tool schema. Use the name shown in the session. Never run `reme` inside ReMe Shell or switch routes to bypass permissions. Check the file before retrying a write with an unknown outcome.

## Find memories

The `file_system` preset indexes Markdown in `daily` and `digest`. The default preset also indexes `auto_memory`, `dream_global` and `project`. To read a transcript, specify its authorized JSONL path in the shell. Use `shell` to verify recent writes or inspect unindexed files.

| CLI example | Purpose |
| --- | --- |
| `reme search query="release" 'tags=["research"]' limit=5` | Rank passages by keyword or filter files by tag |
| `reme list_tags path=remefs://daily order_by=file_count page_size=10` | Discover common tags before filtering |
| `reme traverse path=remefs://daily/meeting.md direction=backward depth=1` | Find notes that link to this one |

- `search` requires a nonempty `query` or `tags`. Narrow the scope with `path`. The default `limit` is 5. Use `tag_match=all` to require every tag. The default is `any`.
  - With `query`, optionally filter by tag. The default BM25 ranking returns passages with paths and line ranges. Set `context_lines=0` for matching lines alone, or keep the default of 2. Omit `page`.
  - With `tags` alone, page through files by path, starting at `page=1` with a maximum `limit` of 1,000. Omit `context_lines`.
- `list_tags` counts visible files, optionally scoped by `path`. The default `order_by=tag` sorts ascending. `file_count` defaults to descending. Override with `order=asc` or `desc`. Pages start at `page=1`. The default `page_size` is 100 and the maximum is 1,000.
- `traverse` accepts a file or an array of files in `path`. Set `direction` to `forward` for outgoing links, `backward` for incoming links, or keep `both`. The default `depth` is 1. Zero returns only the starting nodes.

For example, find a release decision in research notes and follow its link to the meeting notes. Substitute the actual paths returned. Prefix relative paths in tag and link results with `remefs://`.

```bash
reme list_tags order_by=file_count page_size=10
reme search 'tags=["research"]' page=1
reme search query="release" 'tags=["research"]' context_lines=1
reme traverse path=remefs://daily/release.md direction=forward
reme shell cmd="sed -n '1,12p' remefs://daily/meeting.md"
```

## Read and change files

| CLI example | Purpose |
| --- | --- |
| `reme shell cmd="sed -n '1,3p' remefs://daily/meeting.md"` | Read text, browse, search or append |
| `reme update_frontmatter path=remefs://daily/meeting.md key=description value="Release notes" expected_version=v1` | Set one Markdown field. Replace v1 with the version from reme.stat(path).version. |
| `reme apply_patch < changes.patch` | Create, overwrite, edit or delete UTF-8 files |
| `reme view_image path=remefs://daily/board.png detail=high` | Inspect an image at `high` or `original` detail |
| `reme python code="print(reme.head('remefs://daily/meeting.md', n=3).text)"` | Preview three lines or combine steps in a script |

- Read a whole file with `cat remefs://daily/meeting.md`. The `sed` example reads lines 1 through 3 inclusive. Use `>>` to append or `>` to overwrite.
- Use workspace-relative patch paths such as `daily/meeting.md`. `*** Add File` creates or overwrites a file with the supplied `+` lines. Use `*** Update File` for a local edit and include context to disambiguate repeated lines. Use `*** Delete File` to remove a file. Changes run in order. Check which changes persisted before retrying a failed patch.
- Use `tee --create-only` to protect existing files or `tee -a` to append. Plain `tee` overwrites. Python accepts `reme.tee(path, stdin=text, create_only=True)` or `append=True`. For concurrent edits, get `v = reme.stat(path).version` before reading, require a valid version, and pass `expected_version=v` when saving. Reread on conflict.

Both `reme shell` and `reme python` accept a positive `execution_timeout` in seconds. CLI `timeout` controls the client wait. Each invocation starts fresh. See the command and code examples below.

## Pass multiline text from Bash

For CLI calls, omit the body argument and use a quoted heredoc. Bash passes `$note` and quotes through to ReMe. Keep each closing marker alone at the start of its line. For direct tools or MCP, pass the same text as a string in `cmd`, `code` or `patch` without the outer CLI command or heredoc markers.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/plan.md
+# Plan
+TODO Publish docs
*** End Patch
PATCH

reme shell <<'EOF'
notes=remefs://daily
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
EOF

reme python <<'PY'
for line in reme.cat("remefs://daily/plan.md").text.splitlines():
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/plan.md
@@
-TODO Publish docs
+DONE Publish docs
*** End Patch
PATCH
```

An explicit body argument takes precedence. Standard input preserves whitespace and the final newline. Empty input fails. Only pass trusted programs to `shell` and `python`.

## Transfer files between the agent and ReMe

Use an absolute `local_path` on the machine running the CLI and a full `remefs_path` in the workspace. Files and directories take the same arguments. Identical files are skipped. Set `overwrite=true` only for intentional replacement. Tool-based transfers need a local `transfer_dir` grant. Network `/mcp` omits transfers.

```bash
reme upload local_path="$PWD/plan.md" remefs_path=remefs://daily/plan.md
reme download remefs_path=remefs://daily/plan.md local_path="$PWD/copy.md"
```

## Context and reminders

The `default` and `studio` presets also index Markdown under `remefs://auto_memory/`, `remefs://dream_global/` and `remefs://project/`. Use `reme list_context` to find an overview, then read its `origin_path` if available. Follow relative links from that file's directory. Check `reme help` for available commands.

| CLI example | Purpose |
| --- | --- |
| `reme list_context type=session` | Find a session handoff |
| `reme list_projects` | List project and working directory bindings |
| `reme manage_agent action=list` | Check which agents are enabled or have pending input |
| `reme manage_reminder action=list` | List pending reminders for this recipient |

The service schedules `watch_codex`, `watch_claude`, `run_auto_memory`, `run_dream_global` and `run_dream_project`. Only the active task can access its inputs with `read_inbox`. In a background task, use the tools registered for that batch and write only inside its target directory.

## Check the service and indexes

| CLI example | Purpose |
| --- | --- |
| `reme help` | List visible operations by their raw names and inspect parameter hints |
| `reme health_check` | Check service health |
| `reme version` | Identify the version of the connected ReMe service |

Run `reme start` for the default Context Layer or `reme start config=file_system` for files and retrieval alone. HTTP listens at `http://127.0.0.1:2333` with MCP mounted at `/mcp`. Inside the default `.reme` workspace, `file_system.default` uses writable `storage.local` rooted at `.`. The `storage_dir` and `index_dir` settings are `storage` and `indexes`. Always address workspace files by URI.

A `healthy` service may still be rebuilding an index. On `index_rebuilding`, run `reme health_check show_metadata=true` and inspect each index's `index_ready` under `health.components` in the returned metadata. Use the shell to check the sources directly while waiting.

| Index | Source |
| --- | --- |
| `keyword_index` | BM25 over Markdown body text |
| `tag_index` | Local index of Markdown front matter such as `memory_tags: [research]`, up to 3 tags per file and 64 characters per tag |
| `file_graph` | Follow inline Markdown links, reference links and wikilinks in either direction. `[[b]]` looks for a sibling `b.md` first and then a unique readable indexed match. Use a full path like `[[daily/b.md]]` for duplicate names. |

The internal `refresh_indexes` Job batches ReMe writes for 0.25 seconds and drains the queue every 30 seconds. The internal `reconcile_indexes` Job checks external changes at startup and daily at 03:00 in the application time zone. These Jobs run one at a time and are private by default.

## Use the Linux-style shell

Use `rg` or `grep -r` to search visible text files recursively. `reme.grep()` also searches all text formats by default. For Markdown only, pass `-g '*.md'` or `glob="*.md"`. The last matching glob wins. A positive `-g` pattern can match hidden files. Use `--hidden` to enter hidden directories. `rg -c` omits zero counts unless you add `--include-zero`.

`rg --files remefs://project/{src,tests} | rg 'base.py' | head -5` lists both directories and filters the file names for the first five matches. With no explicit path, piped `rg` reads upstream even when the pipe is empty. Use `rg --help` to check supported options.

`shell` has 44 built-in command names. Search and sort run in ReMe's native Rust engine. Only a subset of Linux flags is supported, and grants can restrict available commands. Each call starts fresh. Use full `remefs://` paths. The shell cannot run `cd`, `pwd`, or arbitrary host programs.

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

Use `|` to pipe output, `<` to read a file, `>` to overwrite, and `>>` to append. Chain commands conditionally with `&&` or `||`. Loops support `for … in …; do …; done`, `break`, and `continue`.

Use `if …; then …; else …; fi` inside loops and pipe the output after `done`. Store a value for this call with `d=$(ls -td remefs://project/tmp/*/ | head -1)` and refer to it as `"$d/service.log"`. Use `<<'EOF'` for literal input ending with `EOF` on its own line. Keep `2>/dev/null` as written to discard diagnostics for one command.

If a variable or an input to `xargs` can start with `-`, use `--` before that argument, as in `echo -- "$value"` or `xargs -I{} echo -- {}`.

**Which daily notes mention open tasks?** Suppose `remefs://daily/meeting.md` has these three lines and `remefs://daily/sync.md` repeats the first one.

```text
TODO Lin Check API
TODO Zhou Update docs
TODO Lin Add tests
```

Use `rg` to find lines starting with `TODO ` in Markdown files. The `-n` flag includes line numbers and `head` limits the preview to five matches.

```bash
reme shell cmd="rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"
```

This returns **four lines**. One reads `remefs://daily/meeting.md:2:TODO Zhou Update docs`. The `2` is the line number. To see the surrounding text, use the `sed` example in the table to read lines 1 through 3.

## Run multi-step tasks with sandboxed Python and CodeAct

Use Python for requests like “Count each task once” or “Compare the two lists and find missing items.” With **CodeAct**, the agent writes a short program that searches files, applies rules, and returns the result in a single tool call. Intermediate data stays in the sandbox, so the model can read just the final output.

Pass the script as `code` to `python` and use `print` for output. For example, run `reme python code="print(reme.ls('remefs://daily'))"` from the CLI. Each call runs in a fresh WASI sandbox without direct access to host files or the network. The shell's `python -c` uses the same sandbox model.

Use the following methods on the preloaded `reme` object. Use `remefs://` addresses for `path`, `src`, and `dst`. Pass arguments after `*` by keyword. Current grants still apply.

| Python method and defaults | Purpose and result |
| --- | --- |
| `reme.ls(path="remefs://", *, hidden=False)` | List entries one level deep |
| `reme.stat(path)` | Inspect `path`, `kind`, `size` and `version` |
| `reme.find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False)` | Find entries recursively. Filter by `file` or `directory` |
| `reme.grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, limit=100)` | Get `matches` and `truncated`. Each hit has `path`, `line`, `text` |
| `reme.cat(path, *, number=False)` | Read a file. Set `number=True` to number the lines |
| `reme.head(path, *, n=10)` | Read the first n lines |
| `reme.tail(path, *, n=10)` | Read the last n lines |
| `reme.sed(script, path=None, *, stdin=None, quiet=False)` | Filter one file or `stdin`. `reme.sed("2,4p", path, quiet=True).text` selects lines 2–4 and leaves the file intact |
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

- **For structured matches**, use `reme.grep()`. It uses the `rg` search engine and returns up to 100 matches by default. Check `truncated` before counting. Use `shell` for `rg` or `grep` flags and pipelines.
- **For text**, use `.text`. It raises on failure or truncation to prevent partial rewrites. `.stdout` contains bytes. A truncated `tee` echo can still mean a complete write. Check the file before retrying.
- **For copies and moves**, existing destinations are protected by default. Set `overwrite=True` for intentional replacement, equivalent to `--overwrite` in the shell.

**How many distinct tasks does each person have?** Search again so the five-line preview cannot limit the count. Split each line into status, owner, and task. Keep a set of unique tasks per owner.

```python
hits = reme.grep("^TODO ", "remefs://daily", glob="*.md")
if hits.truncated:
    raise ValueError("Incomplete results. Search in batches and deduplicate across batches.")

tasks = {}
for hit in hits.matches:
    _, owner, task = hit.text.strip().split(maxsplit=2)
    tasks.setdefault(owner, set()).add(task)

report = "\n".join(f"{name} {len(items)}" for name, items in sorted(tasks.items()))
print(report)
```

“Check API” appears twice. That leaves **three tasks**, two for Lin and one for Zhou. If the user asks to save the report, add `reme.tee("remefs://digest/todo.md", stdin=report, create_only=True)` to the same script. Earlier writes can persist if a script fails. Check the files in `changed_paths` before retrying.
