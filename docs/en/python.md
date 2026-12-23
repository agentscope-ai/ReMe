# Python CodeAct

Two notes contain three task lines. You want to merge duplicates and still know where each mention came from. Python can collect the filename and line number for each task as it reads.

## Read one line first

Prepare the [original quick start notes](./quick_start.md#notes). Send this block to `reme python` in terminal two.

```bash
reme python <<'PY'
path = "remefs://project/mailer/tue.md"
print(reme.cat(path).text.splitlines()[0])
PY
```

```text
The server accepted mail 42 before the client timed out.
```

[ReMe](../../reme/steps/file_system/execution.py) runs the code in an isolated Python environment called a sandbox. It supplies a `reme` object for permitted file operations. Use it for `remefs://` paths. Local packages, host paths and network access are unavailable.

![The WASI guest calls the reme SDK. RemeBridge checks operations before accessing the shared file system.](../figure/reme5/files.svg)

## Does a two-item page miss the third match?

```bash
reme python <<'PY'
root = "remefs://project/mailer"
hits = reme.iter_grep("^TODO ", root, glob="*.md", page_size=2)
print(sum(1 for hit in hits))
PY
```

The result is `3`. `page_size=2` sets the maximum per page. [ReMe](../../reme/components/file_system/python/iterators.py) fetches the next page as you iterate, so the last match counts too. To preview two results, use `reme.grep("^TODO ", root, limit=2)` and inspect `.matches` and `.truncated`.

## Summarize tasks across files

Start with the two [quick start notes](./quick_start.md#notes). The script uses `iter_grep` to page through matches, groups identical tasks and ranks the top five by frequency. It shows up to three sources per task. The sample output uses the original notes.

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
tasks = defaultdict(list)
for hit in reme.iter_grep("^TODO ", root, glob="*.md"):
    task = hit.text[5:].strip()
    if task:
        tasks[task].append(hit.path + ":" + str(hit.line))

ranked = sorted(tasks.items(), key=lambda item: (-len(item[1]), item[0]))
lines = ["TODO (" + str(len(tasks)) + ")"]
for task, refs in ranked[:5]:
    lines.append(str(len(refs)) + "x " + task)
    lines.extend("  " + ref for ref in sorted(refs)[:3])
report = "\n".join(lines)
print(report)
PY
```

```text
TODO (2)
2x trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
1x test retry with the same message ID
  remefs://project/mailer/tue.md:3
```

`TODO (2)` counts distinct tasks. The first appeared twice. Follow the paths and line numbers to verify both occurrences. This script only reads files. For a tool call, pass the code from `from collections` through `print(report)` directly in `code`, preserving indentation.

To save the report in a writable directory, add this line after `print(report)` in the same script. Variables do not carry across calls. The `create_only=True` option protects existing files.

```python
reme.tee(root + "/todos.txt", stdin=report, create_only=True)
```

## Choose a reading method

| Goal | Method | Result |
| --- | --- | --- |
| Read a small file | `reme.cat(path).text` | Complete text or an error if the read failed or was truncated |
| Detect edits | `reme.stat(path).version` | Current version for checking a write |
| Find files | `reme.iter_find(root, name="*.md", kind="file")` | File entries with `.path` |
| Read a large file | `reme.iter_lines(path)` | One line at a time, without line endings by default |
| Find every match | `reme.iter_grep(pattern, root)` | Each hit has `.path`, `.line` and `.text` |

Read one line at a time and skip files with no open tasks, such as a summary. Even a long note need not fit in a Python list.

```bash
reme python <<'PY'
root = "remefs://project/mailer"
counts = {}
for entry in reme.iter_find(root, name="*.md", kind="file"):
    lines = reme.iter_lines(entry.path)
    count = sum(line.startswith("TODO ") for line in lines)
    if count:
        counts[entry.path] = count
for path in sorted(counts):
    print(path, counts[path])
PY
```

```text
remefs://project/mailer/mon.md 1
remefs://project/mailer/tue.md 2
```

## Update an existing note {#version}

To add a heading without changing Monday’s original line numbers, work on a copy. [`create_only=True`](../../reme/components/file_system/python/sdk.py) protects existing files. Inspect `exit_code` to check whether the write succeeded.

```bash
reme python <<'PY'
source = "remefs://project/mailer/mon.md"
copy = "remefs://project/mon-practice.txt"
result = reme.tee(copy, stdin=reme.cat(source).text, create_only=True)
if result.exit_code:
    raise RuntimeError(result.stderr)
print(reme.cat(copy).text.strip())
PY
```

If the destination exists, stop and choose a new filename in both snippets. Continue only with the copy you just made.

```bash
reme python <<'PY'
p = "remefs://project/mon-practice.txt"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Monday"):
    result = reme.tee(p, stdin="# Monday\n\n" + body, expected_version=v)
    if result.exit_code:
        raise RuntimeError(result.stderr)
print(reme.cat(p).text.strip())
PY
```

Read the version before the body. `expected_version=v` asks ReMe to save only if that version is still current. If another writer saved first, reread the note and merge the differences. Removing the check could lose their edits.

## Recover from an error

- **A variable is missing.** Each `reme python` starts fresh. Put related code in one script and save persistent results to a file.
- **Too much output.** Print counts and a few sources. Put `cli_json=true` between `reme python` and `<<'PY'` to inspect `metadata.reme_python`.
- **Memory or time limit reached.** Narrow the directory or file pattern and process entries as they arrive. The detailed report stores every source. Use counters if you need only totals. [Default limits](../../reme/schema/python_execution.py) include 256 MiB memory. Check for completed writes before retrying.
