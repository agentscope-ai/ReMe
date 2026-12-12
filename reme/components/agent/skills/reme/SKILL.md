---
name: reme
description: Find, read, and update notes, images, and project files in a ReMe workspace. Use for remefs:// paths, cross-file searches, deduplication, summaries, and batch edits. Supports a Linux-style shell and sandboxed Python (CodeAct) through agent tools, MCP, or the CLI.
---

# Using ReMe

Choose by the result the user wants. **Read a file or fix a passage** with a direct file tool. **Find matching files or lines** with the shell. **Apply rules, combine records, or generate a report** with Python.

`remefs://` is the workspace root. By default, you can read and write `daily`, `digest`, and `project` and read `resource`. Follow the current tool's grants.

## Seven file tools

| Tool | When to use it | Example arguments (independent calls) |
| --- | --- | --- |
| `reme_read` | Read source text. Line numbers start at 1 and include both ends | `{"path":"remefs://daily/meeting.md","start_line":1,"end_line":3}` |
| `reme_view_image` | Inspect a whiteboard photo or screenshot | `{"path":"remefs://resource/board.png"}` |
| `reme_write` | Create by default. Use `append` to add text or `replace` to rewrite the file | `{"path":"remefs://digest/summary.md","content":"3 tasks remain."}` |
| `reme_edit` | Fix one passage. By default the old text must occur exactly once | `{"path":"remefs://daily/meeting.md","old":"TODO Lin Add tests","new":"DONE Lin Add tests"}` |
| `reme_apply_patch` | Change several passages or files. Use workspace-relative paths in patch headers | `{"patch":"*** Begin Patch\n*** Update File: daily/meeting.md\n@@\n-TODO Zhou Update docs\n+DONE Zhou Update docs\n*** End Patch"}` |
| `reme_shell` | List a directory, find files, or filter lines | `{"cmd":"ls remefs://daily"}` |
| `reme_python` | Combine file operations and calculations in one script | `{"code":"print(reme.read('remefs://daily/meeting.md').content)"}` |

When editing text you have read, pass the `version` from `reme_read` as `expected_version` to `reme_edit` or `reme_write`. Reread on conflict. Verify the affected lines after writing.

## Use the Linux-style shell

Use `rg` or `grep -r` to search visible text files recursively. `reme.grep()` also searches all text formats by default. For Markdown only, pass `-g '*.md'` or `glob="*.md"`. The last matching glob wins. A positive `-g` pattern can match hidden files. Use `--hidden` to enter hidden directories. `rg -c` omits zero counts unless you add `--include-zero`.

`rg --files remefs://project/{src,tests} | rg 'base.py' | head -5` lists both directories and filters the file names for the first five matches. With no explicit path, piped `rg` reads upstream even when the pipe is empty. Use `rg --help` to check supported options.

`reme_shell` has 44 built-in command names. Search and sort run in ReMe's native Rust engine. Only a subset of Linux flags is supported, and grants can restrict available commands. Each call starts fresh. Use full `remefs://` paths. The shell cannot run `cd`, `pwd`, or arbitrary host programs.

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

Pass these arguments to `reme_shell`. The `rg` command finds lines starting with `TODO ` in Markdown files. The `-n` flag includes line numbers and `head` limits the preview to five matches.

```json
{"cmd":"rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"}
```

This returns **four lines**. One reads `remefs://daily/meeting.md:2:TODO Zhou Update docs`. The `2` is the line number. To see the surrounding text, use the `reme_read` example in the table to read lines 1 through 3.

If you only know the topic, try `search` on indexed notes. Use `list_tags` to browse tags or `traverse` to follow links. Call these three ReMe tools directly outside the shell.

## Run multi-step tasks with sandboxed Python and CodeAct

Use Python for requests like “Count each task once” or “Compare the two lists and find missing items.” With **CodeAct**, the agent writes a short program that searches files, applies rules, and returns the result in a single tool call. Intermediate data stays in the sandbox, so the model can read just the final output.

Pass the script as `code` to `reme_python` and use `print` for output. Each call runs in a fresh WASI sandbox without direct access to host files or the network. The shell's `python -c` uses the same sandbox model.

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

- **For structured matches**, use `reme.grep()`. It uses the `rg` search engine and returns up to 100 matches by default. Check `truncated` before counting. Use `reme_shell` for `rg` or `grep` flags and pipelines.
- **For copies and moves**, existing files are protected by default. Passing `overwrite=True` to `reme.cp()` or `reme.mv()` currently fails. If replacement is intended, use `cp --overwrite` or `mv --overwrite` in `reme_shell`.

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

## Access through an agent, MCP, or the CLI

If the agent already has the tools, pass the JSON arguments above directly. External agents can connect to the default MCP endpoint at `http://127.0.0.1:2333/mcp`. For CLI access, start `reme start config=default` in one terminal. In another, check the available jobs and run the same query.

```bash
reme help
reme reme_shell cmd="rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"
```

Transfer files with `reme upload` or `reme download`. Set `local_path` to an absolute client path and `remefs_path` to the workspace URI.
