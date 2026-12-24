# Python execution

<a id="python-codeact"></a>
A [shell pipeline](./shell_engine.md) can reduce three task entries to two distinct tasks. Now ask **which task appears in notes from different days, and on which lines?** Deduplicating the text first loses the sources. Python lets an agent keep the evidence for each match and return just the relevant result.

## One call, two citations

Use the [two original notes](./quick_start.md#notes). Each file represents one day. Count distinct paths for each task so that repeating a line twice in one note still counts as one day.

```bash
reme python <<'PY'
root = "remefs://project/mailer"

def first_mentions(day):
    path = f"{root}/{day}.md"
    hits = reme.grep("-n", "^TODO ", path)
    if hits.exit_code not in (0, 1) or hits.truncated:
        raise RuntimeError(hits.stderr or "Incomplete search")
    lines = {}
    for row in hits.splitlines():
        number, task = row.split(":TODO ", 1)
        lines.setdefault(task.strip(), f"{path}:{number}")
    return lines

mon = first_mentions("mon")
tue = first_mentions("tue")
for task in sorted(mon.keys() & tue.keys()):
    print(task, mon[task], tue[task], sep="\n  ")
PY
```

```text
trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
```

`first_mentions` keeps the first location for each task on a given day. The intersection `mon.keys() & tue.keys()` contains only tasks present on both days. Here only `trace message 42` appears in both notes.

## Where does the code run?

`reme python` sends code to the running service. [PythonStep](../../reme/steps/file_system/execution.py) calls the file system within the request’s grants. [PythonRunner](../../reme/components/file_system/python/runner.py) sends the code and SDK to a [worker](../../reme/components/file_system/python/worker.py). The worker runs each script in a fresh WASI environment. WASI is an interface through which WebAssembly programs use external capabilities.

The service can reuse a warm worker process. Each script gets fresh variables, so the next call cannot see `mon`. To keep a result, explicitly write it to an authorized workspace file.

![Scripts in WASI access workspace files through RemeBridge](../figure/reme5/files.svg)

## How do both interfaces run the same command?

Shell routes `python` and `python3` to the same [PythonRunner](../../reme/components/file_system/python/runner.py). With `-c` the argument supplies the code and a pipe can supply data. A static `python - <<'PY'` script uses the same runner. Publishing only Shell keeps this feature available under the configured [grants](./configuration.md#commands).

1. The [command registry](../../reme/components/file_system/shell/registry.py) defines names and options. Shell and Python share the file system’s [`commands`](./configuration.md#commands). Each Step and the current task can narrow that list. Scripts run with `python -c` can use only commands allowed by both steps. Use `test` for conditions. A sandbox cannot start another Python sandbox.
2. The [guest SDK](../../reme/components/file_system/python/sdk.py) sends `reme.grep("-n", "^TODO ", path)` as the argument list `["grep", "-n", "^TODO ", path]` with optional standard input kept separate. Spaces, dollar signs and pipes within arguments are literal.
3. [RemeBridge](../../reme/components/file_system/python/rpc.py) validates the request. The [executor](../../reme/components/file_system/shell/executor.py) passes literal arguments through [Shell preflight](../../reme/components/file_system/shell/preflight.py) and execution. The same checks cover paths, options and any command invoked by `xargs`.
4. The [invocation context](../../reme/components/file_system/runtime/context.py) captures standard output, diagnostics, exit status and file changes for each command separately. The sandbox uses `stdout` from [ShellResult](../../reme/schema/shell.py) as the string value of [CommandResult](../../reme/components/file_system/python/sdk.py) and keeps the remaining fields as attributes. The output of `grep -n` starts with a line number. Splitting once at `:TODO ` preserves any colons in the task itself.

## How does a command result relate to the script result?

When `grep` finds no match, `result.exit_code` is 1 and `result == ""`. The script can continue to the next note. Only output written by the script reaches the outer display. To pass through a command’s exit status, use `raise SystemExit(result.exit_code)`.

- **Truncation.** Check `truncated` separately for the command and the outer script. Each display has a default 64 KiB shared by stdout and stderr. Use `grep -c` to count first or pipe data into `python -c` in Shell. Python buffers the pipe input up to a default of 8 MiB.
- **Shared limits.** Commands in one script share a deadline, read and write budgets and command count. The [Python defaults](../../reme/schema/python_execution.py) allow 256 MiB of memory and 1,000 host calls. [Command and pipe limits](../../reme/schema/shell.py) apply across calls.
- **Writes.** Each command’s `changed_paths` covers its own writes. The outer script reports committed changes even if later code fails. Check the files before retrying and use [version checks](./python.md#version) when updating an existing note.
