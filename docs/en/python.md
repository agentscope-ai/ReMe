# Python CodeAct

Use Shell for a known line and Python for logic across files. Each `reme python` call runs in a fresh WASI sandbox. The preloaded `reme` object provides authorized file operations. Host Python packages, network access and host paths are unavailable.

![Shell and Python use authorized workspace paths](../figure/reme5/files.svg)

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

- Preview matches with `reme.grep(pattern, path, limit=10)`. Read `.matches` and check `.truncated`. Use `reme.iter_grep` for full counts.
- Walk directories with `reme.iter_find(path, name="*.md", kind="file")` and stream large text files with `reme.iter_lines(path)`. All three iterators support `page_size`. Per-call resource limits still apply.
- Read short files with `reme.cat(path).text`. Accessing `.text` raises on failure or truncated output. See the [built-in Skill](./reference/skills.md) for the full list of methods and parameters.

## Update an existing note

This adds a heading to Monday’s sample note, shifting the original line numbers.

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Monday"):
    reme.tee(p, stdin="# Monday\n\n" + body, expected_version=v)
PY
```

A version conflict indicates a concurrent edit. Read the latest text and reconcile before resubmitting. Earlier writes can survive an interrupted script. Check the files before retrying.
