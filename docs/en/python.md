# Python CodeAct

[Shell](./shell.md) found three task lines. Two describe the same task. Group them in Python to list the two distinct tasks and keep each filename and line number.

## Read one line first

These examples use the WASI sandbox in `reme-ai[python]` on the server. Without WASI, Python is disabled by default. If an administrator explicitly enables [host execution](./python_engine.md) on a server without WASI, scripts run with the service account’s permissions and can access files outside the workspace. This also applies to Python invoked through Shell.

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

[ReMe](../../reme/plugins/file_system/steps/execution.py) runs the code in an isolated Python environment called a sandbox. It supplies a `reme` object for permitted file operations. Use it for `remefs://` paths. Local packages, host paths and network access are unavailable.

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

`TODO (2)` counts distinct tasks. The report shows up to five tasks and three references per task. To save just the task list to a new file, run this complete script. Python prints the tasks and the enclosing shell protects the destination with `set -C`.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
set -C && python3 - <<'PY' > "$dir/todos.txt"
root = "remefs://project/mailer"
hits = reme.rg("-I", "-g", "*.md", "^TODO ", root)
if hits.exit_code not in (0, 1) or hits.truncated:
    raise RuntimeError(hits.stderr or "Incomplete search")
for task in sorted({row[5:].strip() for row in hits.splitlines() if row[5:].strip()}):
    print(task)
PY
SH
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

## Edit an existing note {#edits}

Start with a practice copy. Since `cp` can replace existing files, use a protected redirect. **If creation fails, stop before editing any existing file.**

```bash
reme shell <<'SH'
set -C && cat remefs://project/mailer/mon.md > remefs://project/mon-practice.txt
SH
```

Use [apply_patch](./memory_files.md#patch) to match and change one line. Then use Python to check the byte count. If the line has changed, reread the note before editing.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mon-practice.txt
@@
-TODO trace message 42
+DONE trace message 42
*** End Patch
PATCH
reme python <<'PY'
p = "remefs://project/mon-practice.txt"
size = reme.stat("-c", "%s", p)
if size.exit_code or size.truncated:
    raise RuntimeError(size.stderr or "Incomplete stat")
print(int(size))
PY
```

`reme.tee(path, stdin=text)` overwrites the target. `reme.tee("-a", path, stdin=text)` appends. Check `exit_code` and `changed_paths` for both. To create without overwriting, use the shell redirect above or Add File in a patch.

## Recover from an error

- **A variable is missing.** Each `reme python` starts fresh. Put related code in one script and save persistent results to a file.
- **Too much output.** Print counts and a few sources. Put `--json` between `reme python` and `<<'PY'` to inspect `metadata.reme_python`.
- **Memory or time limit reached.** Narrow the directory or file pattern and process smaller batches. The detailed report stores every source. Use counters if you need only totals. [Default limits](../../reme/plugins/file_system/schema/file_system_config.py) include 256 MiB memory. Check for completed writes before retrying.
