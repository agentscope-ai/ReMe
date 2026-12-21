# Shell

Every `reme shell` starts at the workspace root. The host handles quoting and input redirection. ReMe runs supported commands and options. Variables and working directories do not carry across calls.

## Locate source lines

```bash
reme shell cmd="ls remefs://project/mailer"
reme shell cmd="grep -n TODO remefs://project/mailer/*.md | head -n 3"
reme shell <<'SH'
for note in remefs://project/mailer/*.md; do
  echo "$note"
  sed -n '1,2p' "$note"
done
SH
```

Quoting `'SH'` preserves variables for ReMe. These commands read the two [quick start](./quick_start.md) notes.

## Check the current time

`reme shell cmd="date +%FT%T%z"` uses the application’s `timezone` and includes the UTC offset. Use `reme shell cmd="date -u +%FT%TZ"` for UTC.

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

## Patch a line

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/mon.md
@@
-TODO trace message 42
+DONE trace message 42
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mailer/mon.md"
```

The original line changes after the first patch. Read it again before retrying. For an existing image, use `reme view_image path=remefs://resource/trace.png`. See the [user Skill](./reference/skills.md) for supported commands.
