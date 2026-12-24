# Shell execution

<a id="linux-style-shell"></a>
An agent looking for a single citation can keep the full notes out of its conversation. After creating the [two sample notes](./quick_start.md#notes), run this command.

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

One call returns one matching line with its path and line number, for example `remefs://project/mailer/mon.md:2:TODO trace message 42`. The first file depends on traversal order.

![Python parses and checks the script. Rust matches text and selects lines. After one line, head can close its input.](../figure/reme5/shell.svg)

## Where the script runs

Your terminal handles the outer quotes in `cmd="…"`. The virtual shell in the ReMe service interprets the enclosed script. It accepts a subset of commands and options and never forwards the script to host Bash. The storage host needs no installation of `rg`. Each call starts at the workspace root with fresh variables.

The [Python parser](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/file_system/shell/parser.py) builds a syntax tree. Here is a simplified view of this pipeline.

```text
Pipeline
├─ Command   rg    -n  '^TODO '  remefs://project/mailer
└─ Command   head  -n  1
```

The registry identifies options and path arguments. [Preflight](../../reme/components/file_system/shell/preflight.py) checks the entire program, including substitutions and branches that may never run. It checks static command names, options, known paths and the number of stages. The file system checks actual paths again after variable and glob expansion. See the [Shell guide](./shell.md) for multiline scripts and quoting.

## Where does redirection write?

Moving `>` outside the quotes changes which program performs the write. Compare these forms carefully. Both write files and may overwrite existing contents.

```text
reme shell cmd="echo draft > remefs://project/mailer/check.txt"
reme shell cmd="echo draft" > check.txt
```

In the first line the service’s [executor](../../reme/components/file_system/shell/executor.py) requires a single destination after expansion. It checks write access before starting the pipeline and stages the output. Once the pipeline passes error checks, the [file operations layer](../../reme/components/file_system/runtime/operations.py) replaces content for `>` or appends for `>>`. The [memory file system](./memory_fs.md) determines which backend holds the destination.

In the second line your terminal handles `>`. The service sees only `echo draft`. The client’s output goes to `check.txt` in the current directory. When a write lands somewhere unexpected, first check where the quotes end.

## How a pipeline stops early

**Inside a command**, Storage supplies authorized content. Rust’s `RemeEngine.open()` creates a [`RemeStream`](../../rust/src/runtime/stream.rs) for one operation. The driver advances by the bytes actually consumed and collects events or output. Search preserves file boundaries. Python formats match events into paths, line numbers and text.

**Between commands**, a Python [Pipe](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/file_system/runtime/engine.py) transfers bounded chunks. A producer waits for the consumer to finish a chunk. Once the consumer closes its input, the producer can stop before reading more files. An ordinary Shell call returns one collected result.

The [small-file test](https://github.com/agentscope-ai/ReMe/blob/main/tests/unit/test_shell_batching.py) creates 67 files with exactly one matching line each on both Local and SQLite.

| Operation | Observed storage calls |
| --- | --- |
| Full search | Three bulk requests for 32, 32 and 3 files |
| Same search piped to `head -n 5` | Five on-demand calls to `read_bytes` and no bulk read |

These counts measure calls to the storage interface. Matches near the end may still require a full scan. The following `sort -u` also needs all its input. On the unmodified sample notes the result is `2`.

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort -u | wc -l"
```

Defaults allow eight stages per pipeline, 8 MiB of cumulative pipe traffic per invocation and 64 KiB of displayed output. Check `truncated` for clipped output. Python stages stream bytes under the pipe budget and stop the sandbox when a downstream reader closes early. See [limits](https://github.com/agentscope-ai/ReMe/blob/main/reme/schema/shell.py), [engine protocol](https://github.com/agentscope-ai/ReMe/blob/main/rust/README.md) and [small-file benchmarks](../../benchmark/performance/README.md).

## Why a failed script can leave a file behind

Try these examples in a fresh demo directory where neither `check.txt` nor `missing.md` exists. The first call in each pair intentionally fails. Run the second command separately to check the outcome.

```bash
reme shell <<'SH'
echo draft > remefs://project/mailer/check.txt
if test -f remefs://project/mailer/missing.md; then
  no_such_command
fi
SH
reme shell cmd="test -f remefs://project/mailer/check.txt || echo absent"
```

Preflight rejects the unknown command even inside the inactive branch. No write has run yet. The second command prints `absent`.

```bash
reme shell <<'SH'
echo draft > remefs://project/mailer/check.txt
cat remefs://project/mailer/missing.md
SH
reme shell cmd="cat remefs://project/mailer/check.txt"
```

This time the missing file is discovered when `cat` runs. The earlier write remains, so reading the file returns `draft`. Check the CLI’s `[Modified]` or the structured `changed_paths` before retrying. Read-only pipelines normally report the last stage’s status. Inspect `stages` and `stderr` for upstream results.

To keep track of the notes behind each task, use [Python CodeAct](./python_engine.md) to group matches and count sources.
