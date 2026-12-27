# Explore memory

Email 42 arrived twice. Is it safe to raise the retry limit from one to three? Investigate two project notes and leave a decision for the next agent. **No model or personal session logs required.**

## Before you start

If you tried the [README demo](../../README.md), reuse the running file service. Its task list stays in the session. This exercise creates a separate `mailer` project for the decision and its evidence.

For a first run, [install and start the file service](./installation.md) in an empty directory and leave terminal 1 running. Use terminal 2 for the commands below. Copy each multiline block in full, including the closing `SH` or `PY` on its own line.

```bash
reme health_check
```

Once you see `"ready": true`, continue. Local, SQLite, SSH and SFTP all use the same `remefs://` paths.

## 1. Write two project notes {#notes}

In the `mailer` project, Monday’s note records the recipient’s report. Tuesday’s adds the server’s observation.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir" && set -C &&
if [ ! -f "$dir/mon.md" ]; then
  printf '%s\n' 'Mail 42 arrived twice after a timeout.' \
    'TODO trace message 42' > "$dir/mon.md"
fi &&
if [ ! -f "$dir/tue.md" ]; then
  printf '%s\n' 'The server accepted mail 42 before the client timed out.' \
    'TODO trace message 42' \
    'TODO test retry with the same message ID' > "$dir/tue.md"
fi
SH
```

Existing notes are skipped. With `set -C`, a file created by someone else during the run is safe too. To edit a note with `reme apply_patch`, see [change one line with a patch](./memory_files.md#patch).

Read Tuesday’s note back. If the contents differ, use a fresh demo workspace.

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
TODO trace message 42
TODO test retry with the same message ID
```

With local storage, you can open `.reme/project/mailer/tue.md` directly. Any agent connected to the same service with read access can use the `remefs://` path above.

## 2. Find evidence by keyword {#search}

Suppose you only remember the word “accepted.” Search for it across the project. The `cat` command reads a file directly. The `search` command uses a [full-text index](./indexes/full_text.md) that updates in the background. **If a search returns nothing just after a write, retry the same command shortly.**

```bash
reme search query=accepted path=remefs://project/mailer context_lines=0
```

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

Line 1 of `tue.md` gives the key evidence. The server had already accepted the email when the client timed out. Sending it again could produce another delivery.

## 3. Find all tasks with Shell

Use [Shell](./shell.md) to find lines beginning with `TODO ` and keep each match’s filename and line number.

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

Both `mon.md:2` and `tue.md:2` mention `trace message 42`. Comparing entire output lines would count that task twice because the filenames differ.

## 4. Count distinct tasks by their text

With [Python CodeAct](./python.md), read matching text from each file, trim surrounding whitespace and use a `set` to merge identical strings. The original notes stay unchanged.

<!-- home-demo -->

```bash
reme python <<'PY'
root = "remefs://project/mailer"
tasks = set()
for day in ("mon", "tue"):
    p = f"{root}/{day}.md"
    hits = reme.grep("^TODO ", p)
    ok = hits.exit_code in (0, 1)
    if not ok or hits.truncated:
        raise RuntimeError(
            "Incomplete search"
        )
    for row in hits.splitlines():
        tasks.add(row.strip())
print(len(tasks))
PY
```

**Output**

```text
2
```

The three entries represent two tasks. Trace email 42 and test a retry with the same message ID.

## 5. Check the observations and decide

Each ReMe Shell call starts fresh, so define `dir` again. Read the first mention of email 42 in each note.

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

Monday confirms a duplicate delivery. Tuesday establishes when the server accepted the email. Neither note reports a deduplication test. We decide to **keep one retry until the team tests whether reusing the message ID prevents duplicates**.

## 6. Save the decision and read the project summary {#summary}

First, query the project summary for `mailer`.

```bash
reme list_context type=project project_name=mailer
```

With only the two notes above, `project.items` is empty. The `search` command found the original evidence. The project summary that `list_context` reads has yet to be written.

Create `SUMMARY.md` in the project directory with a relative link to Tuesday’s evidence. The command preserves any existing summary.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
if [ ! -f "$dir/SUMMARY.md" ]; then
  set -C && echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' > "$dir/SUMMARY.md"
fi
SH
```

Repeat the same query after the [index refreshes](./memory_search.md#refresh). If `project.items` is still empty, retry shortly.

```bash
reme list_context type=project project_name=mailer
```

In a fresh workspace, `project.items[0]` should now look like this.

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

The `summary` field contains your decision. The `path` field points to the directory where an agent can follow the link to `tue.md` and verify the evidence. If the result differs, check the existing `SUMMARY.md` and [troubleshoot the query](./context.md#empty).

## How can another agent pick up the work? {#check}

- **Read the decision in another client.** Keep the service running, [connect your agent](./quick_start_agent.md#handoff) and ask it to quote Tuesday’s note.
- **Update a decision as evidence changes.** The file service preserves the decision you wrote. [Edit the note yourself](./memory_files.md) or [explore context](./quick_start_context.md) to see how a model updates a session summary from a new conversation.
