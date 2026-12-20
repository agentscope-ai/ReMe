# Python CodeAct

Use Shell for a known line and Python for logic across files. Each `reme python` call runs in a fresh WASI sandbox. The preloaded `reme` object provides authorized file operations. Host Python packages, network access and host paths are unavailable.

![Shell and Python use authorized workspace paths](../figure/reme5/files.svg)

## Count tasks by project

After [creating the notes](./quick_start.md#notes), iterate over matches with `iter_grep`. Group identical lines and print the original paths and line numbers.

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}:{hit.line}")
for task, sources in tasks.items():
    print(task, *sources)
PY
```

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
