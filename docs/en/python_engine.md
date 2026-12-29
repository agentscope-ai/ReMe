# Python execution

<a id="python-codeact"></a>

This page covers Python inside a file tool. To call Jobs in your own process, see [Embed ReMe in Python](./embedding.md).
A [Shell pipeline](./shell_engine.md) counts two distinct tasks. To show **which task appears on both days**, keep the file names and line numbers too.

## One call, two citations

Use the [two original notes](./quick_start.md#notes). Each file represents one day. Count distinct paths for each task so that repeating a line twice in one note still counts as one day.

```bash
reme python <<'PY'
root = "remefs://project/mailer"

def first_mentions(day):
    path = f"{root}/{day}.md"
    hits = reme.grep("-n", "^TODO ", path)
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

The service’s [PythonStep](../../reme/plugins/file_system/steps/execution.py) checks access for `reme python`. [PythonRunner](../../reme/plugins/file_system/components/file_system/python/runner.py) passes the code and SDK to a [worker](../../reme/plugins/file_system/components/file_system/python/worker.py) that runs each script in a fresh WASI environment. WASI is the interface a WebAssembly program uses to access external resources.

The examples use the WASI runtime from `reme-ai[core]`. Python is disabled by default if this dependency is absent. Only consider `allow_host_python=true` for trusted callers and scripts. Without WASI, this runs scripts with the service account’s permissions, including access to files outside the workspace.

Workers can be reused. Variables live for one call, so save `mon` to an authorized file if you need it later.

![Scripts in WASI access workspace files through RemeBridge](../figure/reme5/files.svg)

## How do both interfaces run the same command?

Shell’s `python` and `python3` share a runner with `reme python`. For `python -c`, an argument provides code and a pipe can supply data. Use `python - <<'PY'` for a static multiline script.

1. The [registry](../../reme/plugins/file_system/components/file_system/shell/registry.py) defines commands and options. When a Python job is configured, [both sets of restrictions](./runtime.md#reader) apply even if clients only see Shell. Use `test` for conditions. Scripts cannot launch Python recursively.
2. The [guest SDK](../../reme/plugins/file_system/components/file_system/python/sdk.py) sends `reme.grep("-n", "^TODO ", path)` as the argument list `["grep", "-n", "^TODO ", path]` with optional standard input kept separate. Spaces, dollar signs and pipes within arguments are literal.
3. [RemeBridge](../../reme/plugins/file_system/components/file_system/python/rpc.py) validates the request. The [executor](../../reme/plugins/file_system/components/file_system/shell/executor.py) passes literal arguments through [Shell preflight](../../reme/plugins/file_system/components/file_system/shell/preflight.py) and execution. The same checks cover paths, options and any command invoked by `xargs`.
4. The [invocation context](../../reme/plugins/file_system/runtime/context.py) collects a [ShellResult](../../reme/plugins/file_system/schema/shell.py). The bridge sends stdout, stderr, exit status and the error code to the sandbox. `reme.grep` returns stdout as a plain string. The outer Job records committed paths and execution time.

## How does a command result relate to the script result?

`reme.exit_code` holds the last command status, like `$?` in Shell. A `grep` with no matches returns an empty string and sets status 1. The script can continue or pass that status through with `raise SystemExit(reme.exit_code)`. Command errors such as missing files raise `subprocess.CalledProcessError`. An uncaught error prints the command’s stderr and ends the script with its exit status.

- **Output limits.** Each command sends up to 8 MiB of combined stdout and stderr to Python by default (`max_pipe_bytes`). Exceeding the limit fails the call. The same bound applies to CLI and direct HTTP output. The outer agent and SDK preview defaults to 64 KiB (`display_bytes`).
- **Shared limits.** Commands in one script share a deadline, read and write budgets and command count. The [Python defaults](../../reme/plugins/file_system/schema/file_system_config.py) allow 256 MiB of memory and 1,000 host calls. [Command and pipe limits](../../reme/plugins/file_system/schema/file_system_config.py) apply across calls.
- **Writes.** The outer Job reports committed paths in `changed_paths` even if later code fails. Read the files before retrying. See [editing examples](./python.md#edits).
