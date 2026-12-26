# Python CodeAct

[Shell](./shell.md) found three task lines. Two describe the same task. Group them in Python to list the two distinct tasks and keep each filename and line number.

## Read one line first

Prepare the [original quick start notes](./quick_start.md#notes). Send this block to `reme python` in terminal two.

```bash
reme python <<'PY'
path = "remefs://project/mailer/tue.md"
print(reme.head("-n", "1", path).rstrip())
PY
```

```text
The server accepted mail 42 before the client timed out.
```

[ReMe](../../reme/steps/file_system/execution.py) runs the code in an isolated Python environment called a sandbox. It supplies a `reme` object for permitted file operations. Use it for `remefs://` paths. Local packages, host paths and network access are unavailable.

With only `shell` exposed, use `python` or `python3` in Shell. Both provide the same sandbox and preloaded `reme` object. Skip `import reme`. Use `-c` to process piped data or `python3 - <<'PY'` for a [multiline script](./shell.md).

![The WASI guest calls the reme SDK. RemeBridge checks operations before accessing the shared file system.](../figure/reme5/files.svg)

## How do Shell commands work in Python?

`reme.grep("-n", "^TODO ", path)` runs the same command as `grep -n '^TODO ' "$path"` in ReMe Shell. Names, options, output and exit codes match. Pass each argument as a separate string, including numbers. Use `stdin=` for text or bytes.

| Goal | Python call |
| --- | --- |
| Inspect raw bytes | `reme.od("-c", path)` or `reme.od("-c", stdin=b"A\n")` |
| Find files | `reme.find(root, "-type", "f", "-name", "*.md").splitlines()` |
| Search a file or directory | `reme.grep("-n", pattern, path)`, `reme.grep("-rn", pattern, root)` |
| Filter by file type | `reme.rg("-g", "*.md", pattern, root)` |
| Sort and deduplicate | `reme.sort("-u", stdin=text).splitlines()` |
| Check supported flags | `print(reme.grep("--help"), end="")` |

Arguments are literal. The pattern `"*.md"` works with `find -name` and `rg -g`. Passing it to `cat` does not expand any paths. Use [Shell](./shell.md) for pipelines, redirection or path expansion. Shell and Python share a [command allowlist](./configuration.md#commands). Run `print(sorted(vars(reme)))` to list the methods in this sandbox. Use `reme.test(...)` for conditions. A sandbox cannot start another Python sandbox.

**The result is the command’s standard output.** It is a string that preserves the original line breaks. Use `result.splitlines()` for lines, `json.loads(result)` for JSON or `print(result, end="")` to print it unchanged.

Check `result.exit_code`, `result.stderr` and `result.truncated` on the original result before processing the text. Calling `strip()`, combining strings or serializing to JSON keeps only the text. A successful `grep -q` returns an empty string with exit code 0. No match also returns an empty string, with exit code 1. The script can continue after a nonzero exit.

<a id="counts"></a>

## What happens when no lines match?

For a single file, `grep -c` produces a count even when there are no matching lines. Reserve `MISSING` for an actual missing file.

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
r = reme.grep("-c", "^DONE ", p)
if (r.error or {}).get("code") == "not_found":
    print("MISSING")
elif r.exit_code in (0, 1) and not r.truncated:
    print(int(r))
else:
    raise RuntimeError(r.stderr or "Incomplete count")
PY
```

Monday’s original note has one `TODO` and no `DONE` lines, so the script prints `0`. Change `^DONE ` to `^TODO ` to see `1`. A missing file prints `MISSING`.

With no matches, `r` is `"0\n"` and `r.exit_code` is `1`. Invalid expressions and missing files can both return `2`, so check `r.error`. Use the string `r` directly. It has no `stdout` attribute. The script can still finish successfully after handling a nonzero command status.

## Summarize tasks across files

Use `rg` to search the directory containing the [two original notes](./quick_start.md#notes) in one call. Split the returned text with `hits.splitlines()`. The `-0` flag places a NUL after each path and `-n` includes the line number. Split once at `\0` and once at `:TODO ` so other colons in paths and tasks stay intact.

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
hits = reme.rg("-0", "-n", "-g", "*.md", "^TODO ", root)
if hits.exit_code not in (0, 1) or hits.truncated:
    raise RuntimeError(hits.stderr or "Incomplete search")

sources = defaultdict(list)
for row in hits.splitlines():
    path, match = row.split("\0", 1)
    number, task = match.split(":TODO ", 1)
    if task.strip():
        sources[task.strip()].append(path + ":" + number)

print("TODO (%d)" % len(sources))
ranked = sorted(sources, key=lambda task: (-len(sources[task]), task))
for task in ranked[:5]:
    print("%dx" % len(sources[task]), task)
    for ref in sources[task][:3]:
        print("  " + ref)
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

`TODO (2)` counts distinct tasks. The first appeared twice. Use the file paths and line numbers to check both mentions. The script prints up to five tasks and three references per task. To save the distinct tasks, append the following code to the same script.

```python
report = "\n".join(sorted(sources)) + "\n"
saved = reme.tee("--create-only", root + "/todos.txt", stdin=report)
if saved.exit_code:
    raise RuntimeError(saved.stderr)
```

## Work with large results

Standard output and standard error share a default display budget of 64 KiB per command. When `truncated=True`, the result is incomplete. Use `grep -c` for line counts. For custom processing, pipe the data into Python before the final display limit applies.

```bash
reme shell <<'SH'
rg -g '*.md' '^TODO ' remefs://project/mailer |
  python -c 'import sys; print(sum(1 for line in sys.stdin))'
SH
```

```text
3
```

The default pipe input limit is 8 MiB. Split larger tasks into batches. Use `reme download` to get original binary files. For small files, `reme.base64("-w", "0", path)` also works. Check that the output is complete and the command succeeded before decoding it in Python. The `cat` command converts text encodings.

## Update an existing note {#version}

Work on a copy to preserve Monday’s original note. By default, `cp` protects existing destinations. If the copy already exists, choose a new filename in both snippets.

```bash
reme python <<'PY'
source = "remefs://project/mailer/mon.md"
draft = "remefs://project/mon-practice.txt"
copied = reme.cp(source, draft)
if copied.exit_code:
    raise RuntimeError(copied.stderr)
print(reme.head("-n", "1", draft).rstrip())
PY
```

Use [apply_patch](./memory_files.md) for targeted edits. To rewrite the whole file, get the version with `reme.stat("--json", path)` before reading the body. The `checked` helper checks the original result before you combine strings so a truncated read cannot replace the full note. If another writer saves first, `--expected-version` prevents overwriting their edit. Reread the file and merge the changes before retrying.

```bash
reme python <<'PY'
import json

def checked(text):
    if text.exit_code or text.truncated:
        raise RuntimeError(text.stderr or "Incomplete output")
    return text

path = "remefs://project/mon-practice.txt"
version = json.loads(checked(reme.stat("--json", path)))["version"]
body = checked(reme.cat(path))
if not body.startswith("# Monday\n"):
    updated = "# Monday\n\n" + body
    saved = reme.tee("--expected-version", version, path, stdin=updated)
    if saved.exit_code:
        raise RuntimeError(saved.stderr)
print(checked(reme.head("-n", "1", path)).rstrip())
PY
```

Plain `tee` overwrites by default. Use `--create-only` for a new file and `-a` to append. Check `exit_code` and `changed_paths` after writing. Even a failed write can echo its input. For patches and image previews use the separate `reme apply_patch` and `reme view_image` commands.

## Recover from an error

- **A variable is missing.** Each `reme python` starts fresh. Put related code in one script and save persistent results to a file.
- **Too much output.** Print counts and a few sources. Put `cli_json=true` between `reme python` and `<<'PY'` to inspect `metadata.reme_python`.
- **Memory or time limit reached.** Narrow the directory or file pattern and process smaller batches. The detailed report stores every source. Use counters if you need only totals. [Default limits](../../reme/schema/python_execution.py) include 256 MiB memory. Check for completed writes before retrying.
