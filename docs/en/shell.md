# Shell

Use Shell to read files, locate exact lines and combine commands. To check when the server accepted an email, find the line containing `accepted` in the project notes.

Keep the [file service](./file_system.md) running in terminal one and prepare the [Monday and Tuesday notes](./quick_start.md#notes). Use terminal two below. Line numbers assume the original files.

```bash
reme shell cmd="rg -n accepted remefs://project/mailer"
```

```text
remefs://project/mailer/tue.md:1:The server accepted mail 42 before the client timed out.
```

`-n` includes line numbers. Here `:1:` means the first line of Tuesday’s note. Read the surrounding lines to see what the team planned next.

## Linux compatibility {#linux}

**ReMe Shell aims to match Linux command defaults.** Within authorized `remefs://` paths, supported options should have the same meaning as on Linux. Default operations should require no extra ReMe flags, and switching [storage backends](./file_system.md) should preserve the result.

`remefs://` is a virtual path. For real files, ReMe uses the existing permissions of the local service account or remote login within the authorized paths and operations. For example, an executable `run.sh` should still run in your terminal after you append a line. See [permissions when saving files](./file_system.md#permissions).

For example, `cp` and `mv` overwrite existing writable regular files by default. `cp` keeps the source file and `mv` moves it. If the destination is a directory, the command places the file inside it, replacing any regular file with the same name. A directory and a regular file cannot replace each other.

On Local and SSH, `cp` and `mv` reject two names for the same file (hard links) and leave both names in place. This check uses the final destination, including the filename inside a destination directory. Two separate files with identical contents can still be copied or moved. SFTP cannot reliably identify hard links.

Even when the destination directory allows new files, `cp` checks write access to each existing file it would replace. If access is denied, that file keeps its contents and permissions. This also applies when copying into a directory or using `cp -r`. `mv` follows the backend’s rename permissions.

A trailing `/` requires a directory. If `approved.md` is a regular file, `mv remefs://project/draft.md remefs://project/approved.md/` fails and leaves both files intact. Only a directory source can create a missing `folder/` with `cp -r` or `mv`.

The same rule applies to reads, removals and writes. `rm note.md/` leaves a regular file intact. With a trailing `/`, `touch`, `tee`, `>` and `>>` cannot create or modify a regular file.

When copying directories, `cp -r` keeps files that exist only at the destination. If two sources map to the same path, plain `cp` and `mv` keep the first write and fail on the second. `mv -n` and `mv --update=none` skip the duplicate silently. `mv --update=none-fail` reports the conflict. All three no-clobber forms continue with the remaining files. Run `reme shell cmd="mv --help"` to see the supported options.

These common options work within the workspace grants. `-f` cannot bypass access checks or make `cp` replace a read-only file.

| Command | Result |
| --- | --- |
| `ls`, `ls -p`, `ls -T 4` | One name per line by default. `-p` adds `/` to directory names. `-T` takes a tab width, usually invisible in a single column |
| `du -b FILE`, `du --apparent-size FILE` | Bytes with `-b`, rounded up to 1 KiB units by default with `--apparent-size`. Directory sizes and allocation depend on storage |
| `find DIR -name '*.md'` | Use a single dash and a separate quoted pattern. `-print0` only emits paths that reach that action |
| `head -n -1 FILE`, `tail -c +2 FILE` | Omit the last line or start at the second byte |
| `diff A B`, `diff -u A B` | Normal and unified format, respectively. Equal files return 0 and differences return 1 |
| `cp -f A B`, `mv -f A B` | Overwrite regular files within the granted scope. Same-file checks still apply |
| `mv --update=none-fail A B` | Rename without overwriting. An existing target produces an error and exit code 1, so a following `&&` command does not run |
| `mv --update=none A B`, `mv -n A B` | Silently skip an existing target and return success. `--no-clobber` is equivalent to `-n`. The last of `-f` and `-n` wins |

ReMe checks static paths against the required read or write grants before starting a script. For example, `cp` needs read access to its source and write access to its destination. `mv` needs write access to both.

If `MISSING` does not exist, both `ls MISSING NOTE` and `find MISSING NOTE` still print the path to the file `NOTE` and report the missing path on stderr. In this case `ls` returns 2 and `find` returns 1. Passing a regular file with a trailing `/` has the same effect.

`cat`, `stat`, `rm` and `tee` also continue after these errors and return 1. For example, `cp MISSING NOTE DIR` can still copy `NOTE` to an existing directory. Check stderr and `changed_paths` before retrying. With `xargs -n 1 cat`, a missing file leaves later batches runnable and the final status is 123.

For `cat MISSING > FILE`, ReMe preserves the original file. Bash can truncate it before reading starts. In `cat MISSING FILE | head -n 1 > OUT`, an early exit by `head` preserves the earlier error and leaves `OUT` unchanged. See the [offline tests](../../tests/unit/test_shell_linux.py) and the [live GNU/Linux comparison](../../tests/linux/test_shell.py).

## Locate source lines

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | sort"
```

The first lists the directory. The second prints lines 1 through 3. The third uses [`rg`](../../reme/plugins/file_system/components/file_system/shell/commands.py) to find lines beginning with `TODO ` and sorts the results. The pipe `|` passes output from the command on the left to the command on the right.

```text
remefs://project/mailer/mon.md:2:TODO trace message 42
remefs://project/mailer/tue.md:2:TODO trace message 42
remefs://project/mailer/tue.md:3:TODO test retry with the same message ID
```

**Three lines describe two tasks.** To make a checklist, remove filenames and line numbers before merging identical lines. Use [Python](./python.md) to keep every source alongside its task.

```bash
reme shell cmd="cat remefs://project/mailer/*.md | grep '^TODO ' | sort | uniq"
```

```text
TODO test retry with the same message ID
TODO trace message 42
```

Piping the text from `cat` leaves filenames out of the matches. `uniq` merges only adjacent duplicates, so `sort` brings identical lines together first.

Use `stat FILE` to inspect a file. In scripts, `stat -c '%s %Y %n' FILE` prints the byte count, modification time in Unix seconds and name. `%F` gives the file type and `%%` prints a percent sign. For targeted edits, use [apply_patch](./memory_files.md#patch).

## Which shell handles the quotes?

Your terminal processes the quotes first, then passes the value of `cmd` to [ReMe Shell](./shell_engine.md) on the service. Each [call](../../reme/plugins/file_system/components/file_system/shell/executor.py) starts at the workspace root with fresh variables.

| Syntax | Effect |
| --- | --- |
| `reme shell cmd="echo hello" > out.txt` | The local terminal writes the output to your computer |
| `reme shell cmd="echo hello > remefs://project/out.txt"` | ReMe handles the redirect inside the quotes and writes to the workspace |
| `reme shell < report.sh` | The local terminal reads the script and ReMe runs it |

`>` and `tee FILE` replace writable files. `>>`, `tee -a FILE` and `tee --append FILE` append. With no file arguments, `tee` copies input to stdout. To create without overwriting, use `set -C && echo hello > "$p"`. This protects only `>` in the current call. It leaves `tee`, appends, `cp` and `mv` unchanged. Use `>|` to allow one overwrite or `set +C` to restore the default. With noclobber enabled and an existing file, `2>/dev/null > FILE` hides the overwrite error, while `> FILE 2>/dev/null` shows it.

Send commands together if they share variables.

## Summarize tasks with a multiline script

This read-only script lists up to three TODOs per Markdown file with line numbers. It skips files without matches. The output below uses the two original [quick start notes](./quick_start.md#notes).

```bash
reme shell <<'SH'
dir=remefs://project/mailer
for note in "$dir"/*.md; do
  test -f "$note" || continue
  hits=$(rg -n '^TODO ' < "$note" | head -n 3)
  if [ -n "$hits" ]; then
    cat <<EOF
$note
$hits
EOF
  fi
done
SH
```

```text
remefs://project/mailer/mon.md
2:TODO trace message 42
remefs://project/mailer/tue.md
2:TODO trace message 42
3:TODO test retry with the same message ID
```

The outer `<<'SH'` passes the script unchanged to ReMe. When calling the tool directly, pass only the script between the delimiters in `cmd`. ReMe reads each note with `<`, pipes the matches to `head` and stores the result in `hits` using `$(...)`. The inner `<<EOF` expands variables. Put the closing `EOF` on its own line without indentation.

To save the entire loop’s output in a writable directory, change the last line to `done > "$dir/todos.txt"`. Use `done >> "$dir/todos.txt"` to append. A conditional also accepts `fi > file` and `fi >> file`. ReMe resolves the destination before the loop or condition runs. Ordinary variable assignments in the block remain visible afterward.

A successful block with no output empties its target with ordinary `>`. To protect an existing target, run `set -C` before the loop and end with `done > "$dir/todos.txt"`.

## Run Python with just the Shell tool

With the default command permissions and an enabled Python Job, `shell` can call `python` or `python3`. Both names use the same [Python runtime](./python.md) with `reme` preloaded. These examples assume WASI. Without WASI, Python is disabled by default. Opting into host execution gives scripts the service account’s permissions. With `-c` the code comes from the argument and piped data goes to `sys.stdin`.

```bash
reme shell <<'SH'
rg -n '^TODO ' remefs://project/mailer | python -c 'import sys; print(sum(1 for _ in sys.stdin))'
SH
```

Use a quoted here-document for a multiline script that reads files itself. This example counts Monday's tasks.

```bash
reme shell <<'SH'
python3 - <<'PY'
r = reme.grep("-c", "^TODO ", "remefs://project/mailer/mon.md")
print(int(r))
PY
SH
```

You can swap `python` and `python3` in either example. A script cannot start another Python sandbox. Shell accepts only static code, so piped data and file paths cannot supply program text. See [command and path permissions](./configuration.md#commands).

If Python, `awk` or `xargs` exits with a nonzero status, ReMe preserves that status and blocks incomplete writes through `>`, `>>` and downstream `tee`, even when `head` stops reading early. Earlier writes remain in place. Read-only pipelines use the last command’s status.

<a id="distinguish-zero-matches-from-missing-files-and-read-failures"></a>

## Distinguish zero matches from missing files and read failures {#exit}

With `grep -c`, check both the count and the exit status. Run these individually against the [original notes](./quick_start.md#notes). The last two commands return a nonzero status.

```bash
reme shell cmd="grep -c '^TODO ' remefs://project/mailer/mon.md"
reme shell cmd="grep -c '^DONE ' remefs://project/mailer/mon.md"
reme shell cmd="grep -c '^TODO ' remefs://project/mailer/missing.md" --json
```

The first command prints `1` and exits with `0`. The second prints `0` and exits with `1` because nothing matched. The third uses `--json`. The CLI exits with `1` for the failed Job. In the response, `metadata.reme_shell.exit_code` is `2` and `metadata.reme_shell.error.code` is `not_found`. Omit `--json` to get the Shell status `2` directly.

In a script, use `$?` for the previous exit status. `2>&1` sends stderr to the current stdout destination. With `> "$file" 2>&1`, both streams reach the file in write order, including writes from WASI Python. With `2>&1 > "$file"`, only stdout goes to the file. `2>/dev/null` discards stderr. See the [Python example](./python.md#counts).

`od -c` shows characters, line endings and nonprinting bytes with octal offsets. It collapses repeated full rows into `*` unless you add `-v`. Read the file directly to inspect its original bytes.

```bash
reme shell cmd="od -c remefs://project/mailer/mon.md"
```

## Extract matches and process JSON

Use `rg --fixed-strings` or `grep -F` for a literal search. Add `-x` to match whole lines or `--no-filename` to omit file prefixes. `cat -A` shows tabs as `^I` and marks each newline with `$`. Basic `sed` patterns use `\(...\)` for capture groups. With `-E` use `(...)`. `jq` supports string interpolation and `as $name` bindings in top-level pipelines.

```bash
reme shell <<'SH'
echo 'mail:42' | sed 's/^\([a-z]*\):\([0-9]*\)$/\2 \1/'
echo '{"id":42,"event":"accepted"}' | jq -r '.id as $id | "\($id)=\(.event)"'
SH
```

Both `rg -o` and `grep -o` print just the matched text. With counting enabled, `rg -co` counts matches and `grep -co` counts matching lines. Here `<` feeds each note to `rg` before counting repeated IDs.

```bash
reme shell <<'SH'
for note in remefs://project/mailer/*.md; do
  rg -o 'message [0-9]+' < "$note"
done | sort | uniq -c
SH
```

Expect two mentions of `message 42`. That count tells you how often the notes mention the ID, not how many emails were delivered.

For logs containing one JSON record per line, try two sample records. `jq -s` collects them into an array and `length` returns `2`.

```bash
reme shell <<'SH'
cat <<'LOG' | jq -s 'length'
{"id":42,"event":"accepted"}
{"id":42,"event":"timeout"}
LOG
SH
```

## Check the current time

```bash
reme shell cmd="date +%FT%T%z"
reme shell cmd="date -u +%FT%TZ"
```

The first command uses ReMe’s time zone and prints the UTC offset. The second shows UTC. Compare logs from different machines in the same time zone.

## What if a command fails or output is cut short?

```bash
reme shell cmd="rg --help"
reme shell cmd="rg -n TODO remefs://project/mailer" --json
```

- **Permission denied.** Check the [shared command allowlist](./configuration.md#commands), the current Step and path grants.
- **Unsupported option.** Check [ReMe’s own help](../../reme/plugins/file_system/components/file_system/shell/help.py). Programs installed on your computer are not automatically available.
- **Large output.** CLI and direct HTTP calls return up to 8 MiB by default and fail above that limit. Agent and SDK [previews](../../reme/plugins/file_system/schema/file_system_config.py) default to 64 KiB and set `metadata.reme_shell.truncated` when shortened. Preview with `head` or summarize in [Python](./python.md).
- **Partial failure.** Inspect `exit_code`, `stderr` and `changed_paths`. Earlier writes may persist. Check for appended text before retrying.

## From command to file operation

[Shell execution](./shell_engine.md) explains when a pipeline stops reading and how commands share limits. To mark a task done, [apply a patch](./memory_files.md#patch) that matches the original text before replacing it.
