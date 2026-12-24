# Explore memory

Email 42 arrived twice. Should the team increase retries from one to three? Check two Markdown notes with Shell, deduplicate tasks with Python and optionally save your decision as a project summary. **No model or session logs required.**

## Before you start

Follow [Install and run ReMe](./installation.md#start) to start the `file_system` service in terminal 1 with a separate demo workspace. Leave it running and use terminal 2 for the commands below.

The same `remefs://` paths and commands work with Local, SQLite, SSH and SFTP. For remote storage, check that the demo directory is empty.

```bash
reme health_check
```

Once you see `healthy`, continue. Copy each multiline command in full, including the closing `SH` or `PY` on its own line.

## 1. Write two project notes {#notes}

This tutorial expands on the README example in a separate demo workspace. Monday's note records the duplicate delivery. Tuesday's note adds what the server observed.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir"
[ -f "$dir/mon.md" ] || printf '%s\n' \
  'Mail 42 arrived twice after a timeout.' \
  'TODO trace message 42' | tee --create-only "$dir/mon.md"
[ -f "$dir/tue.md" ] || printf '%s\n' \
  'The server accepted mail 42 before the client timed out.' \
  'TODO trace message 42' \
  'TODO test retry with the same message ID' | tee --create-only "$dir/tue.md"
SH
```

`[ -f ... ]` checks for an existing file. Only missing notes are written, and `tee --create-only` refuses to overwrite an existing file. A second run can be silent. To edit an existing note, see [change one line with `reme apply_patch`](./memory_files.md#patch).

Read Tuesday’s note back. The first line should contain the server observation, followed by two tasks. If the contents differ, use a fresh demo workspace so the search results and line numbers match.

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
TODO trace message 42
TODO test retry with the same message ID
```

`remefs://` identifies the root of the ReMe workspace. Other agents connected to the same service with read access can use this path to check the note.

## 2. Find evidence by keyword {#search}

Suppose you remember that the server accepted the message but have forgotten the date. Search the project for `accepted`. The `path` option limits the scope and `context_lines=0` shows just the matching line.

```bash
reme search query=accepted path=remefs://project/mailer context_lines=0
```

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

Two details tell you where to verify the result. The file is `tue.md`, and `[1-1]` means the passage starts and ends on line 1 of the original file.

**The server may already have accepted the email when the client times out.** More retries could deliver more copies. We still need to check whether the server recognizes duplicate requests.

Can `cat` read the note while search returns nothing? The former reads the file directly. Search uses a [full-text index](./indexes/full_text.md) that refreshes asynchronously. Retry shortly or continue with Shell.

## 3. Find all tasks with Shell

Look for every line that starts with `TODO `. Use the [Linux-style Shell](./shell.md) to scan the notes and keep each match’s location.

<!-- home-demo -->

```bash
reme shell <<'SH'
dir=remefs://project/mailer
grep -n '^TODO ' "$dir"/*.md |
  sed "s|$dir/||" | sort
SH
```

**Output**

```text
mon.md:2:TODO trace message 42
tue.md:2:TODO trace message 42
tue.md:3:TODO test retry with the same message ID
```

`grep -n` keeps file names and line numbers, `sed` removes the shared directory prefix, and `sort` orders the results by file name. The first entry, `mon.md:2`, points to line 2 of Monday’s note.

Both days mention `trace message 42`. Deduplicating entire output lines would still count that task twice because the file names differ.

## 4. Count distinct tasks by their text

[Python CodeAct](./python.md) runs the same command as the shell. Calling `reme.grep("^TODO ", p)` is equivalent to `grep '^TODO ' "$p"`. Searching one file at a time returns just the matching text. Use `splitlines()` and add the lines to a set to count each task once.

<!-- home-demo -->

```bash
reme python <<'PY'
root = "remefs://project/mailer"
tasks = set()
for day in ("mon", "tue"):
    p = f"{root}/{day}.md"
    hits = reme.grep("^TODO ", p)
    for row in hits.splitlines():
        tasks.add(row.strip())
print(len(tasks))
PY
```

**Output**

```text
2
```

Two tasks remain. Trace message 42 and test a retry with the same message ID. The call to `strip()` trims surrounding whitespace, and `set` collapses identical strings. Different wording still counts separately. Both notes stay unchanged.

## 5. Check the original observations

Read the first mention of email 42 in each note. The `-i` flag ignores case and `head -n 1` keeps one line per note. Every ReMe Shell call starts fresh, so define `dir` again.

<!-- home-demo -->

```bash
reme shell <<'SH'
dir=remefs://project/mailer
for note in "$dir"/*.md; do
  grep -i 'mail 42' "$note" |
    head -n 1
done
SH
```

**Output**

```text
Mail 42 arrived twice after a timeout.
The server accepted mail 42 before the client timed out.
```

Monday confirms a duplicate delivery. Tuesday establishes when the server accepted the email. Neither note reports what happens when a retry uses the same message ID. A reasonable recommendation is to **keep one retry until the team tests deduplication**.

## Optional · Save the decision for another agent {#summary}

First, query the project summary for `mailer`.

```bash
reme list_context type=project project_name=mailer
```

With only the two notes above, `project.items` is empty. The `search` command finds evidence in notes, while `list_context` reads summaries that have already been written.

Save your decision in `SUMMARY.md` in the project directory. Include a relative link to Tuesday’s evidence. The `--create-only` flag tells `tee` to refuse to overwrite an existing summary.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' |
  tee --create-only "$dir/SUMMARY.md"
SH
```

Wait for the [index to refresh](./memory_search.md#refresh), then repeat the same query.

```bash
reme list_context type=project project_name=mailer
```

Find `mailer` in `project.items`. Its `summary` contains the decision you wrote and its `path` points to `remefs://project/mailer`. Another agent can read the decision first and follow the link to verify the evidence.

## Check your results {#check}

| Check | Expected result | If it differs |
| --- | --- | --- |
| Did both files persist? | You can open `mon.md` and `tue.md`. | Check the [service workspace](./file_system.md). |
| Why do three lines give two tasks? | Both notes contain `TODO trace message 42`. | If you see more, look for extra practice files in that directory. |
| Can another agent find the decision? | After the optional exercise, `summary` says to keep one retry. | Read `SUMMARY.md` and [check the query](./context.md#empty). |

You recorded a point-in-time decision. If later tests overturn it, the file service alone leaves the summary unchanged. [Edit it yourself](./memory_files.md) or let ReMe process new conversations.

## Next steps

- **Try a coding assistant.** Keep the service running and [connect your agent](./quick_start_agent.md). Ask it to find the repeated task in the original two notes.
- **Let ReMe update a conclusion.** Press Ctrl+C in terminal 1 to stop the file service, then configure a model in [Explore context](./quick_start_context.md). Work in your usual harness and check the latest session summaries. Your notes remain in their original workspace.
