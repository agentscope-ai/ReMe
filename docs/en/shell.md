# Shell

A teammate wants the exact line confirming the server accepted an email. If you remember the word `accepted`, one Shell command can return the file, line number and original text.

Keep the [file service](./file_system.md) running in terminal one and prepare the [Monday and Tuesday notes](./quick_start.md#notes). Use terminal two below. Line numbers assume the original files.

```bash
reme shell cmd="rg -n accepted remefs://project/mailer"
```

```text
remefs://project/mailer/tue.md:1:The server accepted mail 42 before the client timed out.
```

`-n` includes line numbers. Here `:1:` means the first line of Tuesday’s note. Read the surrounding lines to see what the team planned next.

## Locate source lines

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
reme shell cmd="rg -n '^TODO ' remefs://project/mailer | sort"
```

The first lists the directory. The second prints lines 1 through 3. The third uses [`rg`](../../reme/components/file_system/shell/commands.py) to find lines beginning with `TODO ` and sorts the results. The pipe `|` passes output from the command on the left to the command on the right.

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

## Which shell handles the quotes?

Commands inside `reme shell` run in the service’s [ReMe Shell](./shell_engine.md) through its [executor](../../reme/components/file_system/shell/executor.py). Each call starts at the workspace root with fresh variables.

| Syntax | Effect |
| --- | --- |
| `reme shell cmd="echo hello" > out.txt` | The local terminal writes the output to your computer |
| `reme shell cmd="echo hello > remefs://project/out.txt"` | ReMe handles the redirect inside the quotes and writes to the workspace |
| `reme shell < report.sh` | The local terminal reads the script and ReMe runs it |

`>` can overwrite an existing file. Use `tee --create-only` when creating a new file. Send commands together if they share variables.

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

To save the report in a writable directory, replace the final `done` with `done | tee --create-only remefs://project/mailer/todos.txt`. This refuses to overwrite an existing file.

## Extract matches and process JSON

To count mentions of message IDs, `-o` keeps just the matched text. Here `<` feeds each note to `rg` before counting repeated IDs.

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
reme shell cmd="rg -n TODO remefs://project/mailer" cli_json=true
```

- **Unsupported option.** Check [ReMe’s own help](../../reme/components/file_system/shell/help.py). Programs installed on your computer are not automatically available.
- **Incomplete display.** Check `metadata.reme_shell.truncated`. The default [display limit](../../reme/schema/shell.py) is 64 KiB. Use `head` for a preview or Python’s `iter_grep` for complete counts.
- **Partial failure.** Inspect `exit_code`, `stderr` and `changed_paths`. Earlier writes may persist. Check for appended text before retrying.

## Patch a line

Once you locate a task, follow [the draft example](./memory_files.md#patch) to mark it done. A patch matches the old text before replacing it.
