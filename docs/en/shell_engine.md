# Shell execution

<a id="linux-style-shell"></a>
To check [Linux compatibility](./shell.md#linux), run a command with the same inputs and arguments on Linux and on each ReMe storage backend. Compare standard output, exit status and changes to files. ReMe always enforces workspace permissions and resource limits.

To find a single task in the [demo notes](./quick_start.md#notes), `head` can stop the upstream search as soon as it has a line.

```bash
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | head -n 1"
```

One call returns one matching line with its path and line number, for example `remefs://project/mailer/mon.md:2:TODO trace message 42`. The first file depends on traversal order.

![Python parses and checks the script. Rust matches text and selects lines. After one line, head can close its input.](../figure/reme5/shell.svg)

## Where the script runs

The service’s virtual shell runs `cmd`. Each call starts at the workspace root with fresh variables. The storage host needs no `rg` installation. The [parser](../../reme/plugins/file_system/components/file_system/shell/parser.py) builds a syntax tree.

```text
Pipeline
├─ Command   rg    -n  '^TODO '  remefs://project/mailer
└─ Command   head  -n  1
```

[Preflight](../../reme/plugins/file_system/components/file_system/shell/preflight.py) checks static commands, options, known paths and pipeline length across the script, including command substitutions and unused branches. The file system checks paths again after expansion. See the [Shell guide](./shell.md).

## Where does redirection write?

Compare these two forms. Both can overwrite existing files.

```text
reme shell cmd="echo draft > remefs://project/mailer/check.txt"
reme shell cmd="echo draft" > check.txt
```

- **Inside the quotes**, the service [resolves the redirection](../../reme/plugins/file_system/components/file_system/shell/executor.py) to one writable path. After pipeline checks pass, the [file layer](../../reme/plugins/file_system/runtime/files.py) commits buffered output to the workspace. `>` replaces and `>>` appends. Within a call, `set -C` prevents `>` from overwriting a file. Use `>|` for a single override or `set +C` to restore the default.
- **Outside the quotes**, the local terminal writes `check.txt`. The service receives only `echo draft`.

A `>` or `>>` after `done` or `fi` stages the full block’s output under one `max_redirect_bytes` limit. If a file read fails without a `||` fallback, ReMe discards the staged output and preserves the destination. Other writes already completed inside the block still stand. A `grep -c` with no matches still writes its complete count of `0`.

## How a pipeline stops early

**Inside a command**, Storage supplies authorized content. Rust’s `RemeEngine.open()` creates a [`RemeStream`](../../rust/src/runtime/stream.rs) for one operation. The driver advances by the bytes actually consumed and collects events or output. Search preserves file boundaries. Python formats match events into paths, line numbers and text.

**Between commands**, a [Pipe](../../reme/plugins/file_system/components/file_system/engine.py) passes bounded chunks to the reader. In `cat "$a" "$b" | head -n 1`, the reader can stop after one line and spare `cat` a read of `b`. With `> "$out"` or `| tee "$out"` at the end, the pipe discards any remaining output and waits for `cat` to finish. If `b` is missing, `out` stays intact. The same rule applies to stderr sent through the pipe with `2>&1`.

The [small-file test](../../tests/unit/test_shell_batching.py) creates 67 files with exactly one matching line each on both Local and SQLite.

| Operation | Observed storage calls |
| --- | --- |
| Full search | Three bulk requests for 32, 32 and 3 files |
| Same search piped to `head -n 5` | Five on-demand calls to `read_bytes` and no bulk read |

These counts measure calls to the storage interface. Matches near the end may still require a full scan. The following `sort -u` also needs all its input. On the unmodified sample notes the result is `2`.

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort -u | wc -l"
```

[Defaults](../../reme/plugins/file_system/schema/file_system_config.py) allow eight stages per pipeline, 8 MiB of cumulative pipe traffic per call and up to 8 MiB of output for CLI and direct HTTP requests. Agent and SDK previews show up to 64 KiB and set `truncated` when shortened. Piped Python shares the traffic limit. See the [engine protocol](../../rust/README.md) and [small-file measurements](../../benchmark/performance/README.md).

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

This time the missing file is discovered when `cat` runs. The earlier write remains, so reading the file returns `draft`. Use `--json` to check `changed_paths` before retrying. Read-only pipelines normally report the last stage’s status. Inspect `stages` and `stderr` for upstream results.

To keep track of the notes behind each task, use [Python CodeAct](./python_engine.md) to group matches and count sources.
