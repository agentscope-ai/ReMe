# Python CodeAct

A [shell pipeline](./shell_engine.md) can reduce three task entries to two distinct tasks. Now ask **which task appears in notes from different days, and on which lines?** Deduplicating the text first loses the sources. Python lets an agent keep the evidence for each match and return just the relevant result.

## One call, two citations

Use the [two original notes](./quick_start.md#notes). Each file represents one day. Count distinct paths for each task so that repeating a line twice in one note still counts as one day.

```bash
reme python <<'PY'
root = "remefs://project/mailer"
sources = {}
for hit in reme.iter_grep("^TODO ", root, glob="*.md", page_size=2):
    task = hit.text[5:].strip()
    sources.setdefault(task, {}).setdefault(hit.path, hit.line)

for task, files in sorted(sources.items()):
    if len(files) > 1:
        print(task)
        for path, line in sorted(files.items()):
            print(f"  {path}:{line}")
PY
```

```text
trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
```

The outer dictionary groups by task text. The inner dictionary keeps the first matching line in each file. The second task appears only on Tuesday, so the script leaves it out. Text is compared exactly after trimming whitespace. A paraphrase produces a separate key.

## Where does the code run?

`reme python` sends code to the running service. [PythonStep](../../reme/steps/file_system/execution.py) calls the file system within the request’s grants. [PythonRunner](../../reme/components/file_system/python/runner.py) sends the code and SDK to a [worker](../../reme/components/file_system/python/worker.py). The worker runs each script in a fresh WASI environment. WASI is an interface through which WebAssembly programs use external capabilities.

The service can reuse a warm worker process. Each script gets fresh variables, so the next call cannot see `sources`. To keep a result, explicitly write it to an authorized workspace file.

![Scripts in WASI access workspace files through RemeBridge](../figure/reme5/files.svg)

## How does iter_grep cross the sandbox boundary?

1. **Request an operation.** The [preloaded `reme` object](../../reme/components/file_system/python/sdk.py) sends a method name and arguments to the host. Python’s built-in `open()` cannot treat `remefs://` as a host directory.
2. **Check access.** [RemeBridge](../../reme/components/file_system/python/rpc.py) checks the message format, call count and allowed methods. A method must be available in both the service configuration and the current grants. The [memory file system](./memory_fs.md) still checks each path.
3. **Reuse the search engine.** The [host iterator](../../reme/components/file_system/python/iterators.py) uses the same search plan as `rg` and returns `path`, `line` and `text` for each match. The script can use these fields directly, even if a path contains a colon.
4. **Fetch another page on demand.** With `page_size=2`, the three matches reach the script in two pages. The SDK follows a cursor valid only for this invocation. The agent receives the printed report.

## How much memory does paging save?

Paging bounds how much data enters the sandbox at a time. The host also ends a page when its serialized entries reach 256 KiB. The example’s `sources` dictionary still grows with the number of distinct task and file pairs. If you only need to confirm that a task exists, stop at the first match.

| Task | Method | Consideration |
| --- | --- | --- |
| Preview matches | `reme.grep(..., limit=5)` | Check `.truncated` before treating a preview as a total |
| Aggregate matches | `reme.iter_grep(...)` | Smaller pages generally require more host calls |
| Walk a directory or read a large file | `reme.iter_find(...)` or `reme.iter_lines(...)` | Process entries as they arrive to avoid materializing a list |

## What survives execution?

The [default Python settings](../../reme/schema/python_execution.py) allow 256 MiB of sandbox memory and up to 1,000 RPCs per invocation. Reads, writes, pipes and displayed output have their own [budgets](../../reme/schema/shell.py). Fetching another page consumes an RPC.

- **Clipped output.** For standalone calls, check `truncated` and `exit_code`. Print less by aggregating inside the script.
- **Timeout or cancellation.** The service enforces the deadline across the entire invocation, including file operations. The runner closes outstanding iterators and discards a worker that did not return normally. When Python runs in a pipeline, a downstream stage can also [stop reading early](../../tests/unit/test_shell_extensions.py).
- **Completed writes.** Variables disappear with the sandbox. Committed changes can persist. Check `changed_paths` and the destination before retrying. When editing an existing note, use `expected_version` as shown in the [Python guide](./python.md).
