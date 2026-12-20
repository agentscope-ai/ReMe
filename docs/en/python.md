# Python CodeAct

Use Shell for a known line and Python for logic across files. Each `reme python` call runs in a fresh WASI sandbox. The preloaded `reme` object provides authorized file operations. Host Python packages, network access and host paths are unavailable.

## Merge tasks with source references

Complete [note creation](./quick_start.md#notes). If `handoff.md` already exists, choose another output name.

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
print(len(tasks))
PY
reme shell cmd="cat remefs://project/handoff.md"
```

`iter_grep` iterates through matches. This example merges identical lines and preserves differences in wording. For large outputs, print a count and save details to a file.

## Update an existing note

```bash
reme python <<'PY'
p = "remefs://project/handoff.md"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Handoff"):
    reme.tee(p, stdin="# Handoff\n\n" + body, expected_version=v)
PY
```

A version conflict indicates a concurrent edit. Read the latest text and reconcile before resubmitting. Earlier writes can survive an interrupted script. Check the files before retrying.
