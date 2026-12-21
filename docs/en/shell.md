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
