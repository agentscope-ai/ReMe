---
name: reme
description: Use ReMe through agent tools, MCP, or the CLI to find memories by keyword, tag, or link, read and update remefs:// files, transfer local files, process notes in batches, or check the ReMe service.
---

# Using ReMe

## The ReMe file system

ReMe stores memories as files under the workspace root `remefs://`. After you create `remefs://daily/meeting.md` with `write`, you can open it with `read`, search it with `rg` in the shell, or read it with `reme.read()` in Python. All three access the same file. ReMe can rebuild its indexes from the source files.

| Default directory | Example contents | Default file access | Indexed files |
| --- | --- | --- | --- |
| `remefs://daily/` | Daily logs and meeting notes | Read and write | Markdown |
| `remefs://digest/` | Summaries and decisions | Read and write | Markdown |
| `remefs://project/` | Project files and drafts | Read and write | None |
| `remefs://resource/` | Uploaded attachments and screenshots | Read, upload and download | None |

The default storage uses local files. A database backend uses the same workspace paths. Never translate a `remefs://` URI into a host path. The service may run on another machine. Use host tools for local files and `upload` or `download` to copy files between the host and the workspace.

Choose by the clue you have. **Known path** leads to a direct read. **Topic or tag** leads to indexed search. **Exact words or patterns** lead to the shell. Use Python to deduplicate, count, or combine records. Cite verified paths and line numbers when reporting findings.

## Choose an entry point

- **Agent tools or MCP**. Select the tool bound to the target workspace and follow its current JSON schema. The tables show default names. Hosts may add a server name or namespace. Use the exact name displayed in this session.
- **CLI**. In an authorized host terminal, run `reme <operation> key=value`. Pass each JSON field as one argument. Omit arguments for `{}`. Quote strings containing spaces and wrap JSON arrays in single quotes. Add `host=… port=…` for a remote service.
  - If the service requires a token, set `REME_API_TOKEN` in the CLI environment to the same token the server uses. The CLI reads it automatically. Keep the token out of command arguments and replies.
- Use one route per action. Never switch routes to bypass a grant. Check the destination before retrying a write with an unknown outcome. The tables describe defaults. Session grants determine what is available.

## Find memories

By default, only `.md` files in `daily` and `digest` are indexed. Use `read` or `shell` to verify recent writes or inspect unindexed files.

| Operation | Tool / MCP | CLI | When to use it | Example arguments |
| --- | --- | --- | --- | --- |
| `search` | `reme_search` | `reme search` | Rank passages by keyword or filter files by tag | `{"query":"release","tags":["research"],"limit":5}` |
| `list_tags` | `reme_list_tags` | `reme list_tags` | Discover common tags before filtering | `{"path":"remefs://daily","order_by":"file_count","page_size":10}` |
| `traverse` | `reme_traverse` | `reme traverse` | Find notes that link to this one | `{"path":"remefs://daily/meeting.md","direction":"backward","depth":1}` |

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
reme read path=remefs://daily/meeting.md start_line=1 end_line=12
```

## Read and change files

| Operation | Tool / MCP | CLI | When to use it | Example arguments |
| --- | --- | --- | --- | --- |
| `read` | `reme_read` | `reme read` | Read source text. Line numbers start at 1 and include both ends | `{"path":"remefs://daily/meeting.md","start_line":1,"end_line":3}` |
| `view_image` | `reme_view_image` | `reme view_image` | Inspect a whiteboard photo or screenshot | `{"path":"remefs://resource/board.png","detail":"high"}` |
| `write` | `reme_write` | `reme write` | Create a note. Use `mode=append` to add text or `mode=replace` to rewrite it | `{"path":"remefs://digest/summary.md","content":"3 tasks remain."}` |
| `edit` | `reme_edit` | `reme edit` | Fix one passage. By default the old text must occur exactly once | `{"path":"remefs://daily/meeting.md","old":"TODO Lin Add tests","new":"DONE Lin Add tests"}` |
| `apply_patch` | `reme_apply_patch` | `reme apply_patch` | Change several passages or files. Use workspace-relative paths in patch headers | `{"patch":"*** Begin Patch\n*** Update File: daily/meeting.md\n@@\n-TODO Zhou Update docs\n+DONE Zhou Update docs\n*** End Patch"}` |

`read` starts at line 1 by default. Omitting `end_line` reads to the end or the output limit. Check `truncated` and request further ranges as needed. Images default to `detail=high`. Choose `original` for full detail.

The default `write` mode is `create`. For `edit`, set `count` for an exact match count or `replace_all=true` for every match, never both. When changing existing text, pass the `version` from `read` as `expected_version` to `write` or `edit`. Reread on conflict. Verify the files in `changed_paths` after a change.

## Search source text and process files in batches

| Operation | Tool / MCP | CLI | When to use it | Example arguments |
| --- | --- | --- | --- | --- |
| `shell` | `reme_shell` | `reme shell` | List a directory, find files, or filter lines | `{"cmd":"ls remefs://daily"}` |
| `python` | `reme_python` | `reme python` | Combine file operations and calculations in one script | `{"code":"print(reme.read('remefs://daily/meeting.md').content)"}` |

Both `shell` and `python` accept a positive `execution_timeout` in seconds. CLI `timeout` controls the client wait. Each invocation starts fresh. See the command and code examples below.

## Pass multiline text from Bash

For CLI calls, omit the body argument and use a quoted heredoc. Bash passes `$f` and quotes through to ReMe. Keep each closing marker alone at the start of its line. For direct tools or MCP, pass the same text as a string in `content`, `cmd`, `code` or `patch` without the outer CLI command or heredoc markers.

```bash
reme write path=remefs://daily/plan.md <<'NOTE'
# Plan
TODO Publish docs
NOTE

reme shell <<'EOF'
for f in remefs://daily/*.md; do
    rg 'TODO' "$f" | head -5
done
EOF

reme python <<'PY'
for line in reme.read("remefs://daily/plan.md").content.splitlines():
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

An explicit body argument takes precedence. Standard input preserves whitespace and the final newline. Empty input fails. To write an empty file, pass `content=''`. Only pass trusted programs to `shell` and `python`.

## Transfer files between the agent and ReMe

| Operation | Tool / MCP | CLI | When to use it | Example arguments |
| --- | --- | --- | --- | --- |
| `upload` | `reme_upload` | `reme upload` | Copy a local file or directory to ReMe | `{"local_path":"/work/share/plan.md","remefs_path":"remefs://resource/plan.md"}` |
| `download` | `reme_download` | `reme download` | Copy a file or directory to local disk | `{"remefs_path":"remefs://resource/plan.md","local_path":"/work/share/copy.md"}` |

Use an absolute `local_path` on the agent machine and a full `remefs_path` in the workspace. Tools can access only the granted `transfer_dir`. A direct network `/mcp` connection omits these two tools. For transfers use an authorized local stdio connection or the CLI. Files and directories take the same arguments. Identical files are skipped. Set `overwrite=true` only when replacement is intended. Check copied and skipped counts.

```bash
reme upload local_path="$PWD/plan.md" remefs_path=remefs://resource/plan.md
reme download remefs_path=remefs://resource/plan.md local_path="$PWD/copy.md"
```

## Check the service and indexes

| Operation | Tool / MCP | CLI | When to use it | Example arguments |
| --- | --- | --- | --- | --- |
| `help` | `reme_help` | `reme help` | List visible operations by their raw names and inspect parameter hints | `{}` |
| `health_check` | `reme_health_check` | `reme health_check` | Check service health | `{}` |
| `version` | `reme_version` | `reme version` | Identify the version of the connected ReMe service | `{}` |

The `default.yaml` preset starts with `reme start config=default`. HTTP listens at `http://127.0.0.1:2333` with MCP mounted at `/mcp`. Inside the default `.reme` workspace, `file_system.default` uses writable `storage.local` rooted at `.`. The `storage_dir` and `index_dir` settings are `storage` and `indexes`. Always address workspace files by URI.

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

Pass the command as `cmd` to the shell tool. The `rg` command finds lines starting with `TODO ` in Markdown files. The `-n` flag includes line numbers and `head` limits the preview to five matches.

```json
{"cmd":"rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"}
```

Run the same command from the CLI.

```bash
reme shell cmd="rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"
```

This returns **four lines**. One reads `remefs://daily/meeting.md:2:TODO Zhou Update docs`. The `2` is the line number. To see the surrounding text, use the `read` example in the table to read lines 1 through 3.

## Run multi-step tasks with sandboxed Python and CodeAct

Use Python for requests like “Count each task once” or “Compare the two lists and find missing items.” With **CodeAct**, the agent writes a short program that searches files, applies rules, and returns the result in a single tool call. Intermediate data stays in the sandbox, so the model can read just the final output.

Pass the script as `code` to `python` and use `print` for output. For example, run `reme python code="print(reme.ls('remefs://daily'))"` from the CLI. Each call runs in a fresh WASI sandbox without direct access to host files or the network. The shell's `python -c` uses the same sandbox model.

Use these 17 methods on the preloaded `reme` object. Use `remefs://` addresses for `path`, `src`, and `dst`. Pass arguments after `*` by keyword. Current grants still apply.

| Python method and defaults | Purpose and result |
| --- | --- |
| `reme.ls(path="remefs://", *, hidden=False)` | List entries one level deep |
| `reme.stat(path)` | Inspect one entry's `path`, `kind`, and `size` |
| `reme.find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False)` | Find entries recursively. Filter by `file` or `directory` |
| `reme.grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, limit=100)` | Get `matches` and `truncated`. Each hit has `path`, `line`, `text` |
| `reme.read(path, start_line=1, end_line=None)` | Read text and inspect `content`, `version`, and `truncated` |
| `reme.view_image(path, detail="high")` | Get image data and dimensions. The tool also sends the image to the model |
| `reme.write(path, content, mode="create", expected_version=None)` | Write text and get `changed_paths` and `version` |
| `reme.edit(path, old, new, replace_all=False, count=None, expected_version=None)` | Replace text. Set the expected match `count` or use `replace_all=True` |
| `reme.apply_patch(patch)` | Apply a patch and check `changed_paths` |
| `reme.read_bytes(path)` | Read raw `bytes` |
| `reme.write_bytes(path, data, *, mode="create", expected_version=None)` | Write `bytes` and get `changed_paths` and `version` |
| `reme.sort(*, stdin, unique=False, reverse=False, numeric=False)` | Sort text or bytes by line. Use `result.stdout.decode()` for text |
| `reme.mkdir(path, *, parents=False)` | Create a directory, optionally including parents |
| `reme.touch(path, *, create=True, atime=True, mtime=True)` | Create an empty file or update timestamps |
| `reme.cp(src, dst, *, recursive=False, overwrite=False)` | Copy a file. Use `recursive=True` for directories |
| `reme.mv(src, dst, *, overwrite=False)` | Move or rename |
| `reme.rm(path, *, recursive=False)` | Remove a file. Directories require `recursive=True` |

- **For structured matches**, use `reme.grep()`. It uses the `rg` search engine and returns up to 100 matches by default. Check `truncated` before counting. Use `shell` for `rg` or `grep` flags and pipelines.
- **For copies and moves**, existing files are protected by default. Passing `overwrite=True` to `reme.cp()` or `reme.mv()` currently fails. If replacement is intended, use `cp --overwrite` or `mv --overwrite` in `shell`.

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

“Check API” appears twice. That leaves **three tasks**, two for Lin and one for Zhou. If the user asks to save the report, add `reme.write("remefs://digest/todo.md", report)` to the same script. Earlier writes can persist if a script fails. Check the files in `changed_paths` before retrying.
