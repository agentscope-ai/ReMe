# Shell

Every `reme shell` starts at the workspace root. The host handles quoting and input redirection. ReMe runs supported commands and options. Variables and working directories do not carry across calls.

## Locate source lines

```bash
reme shell cmd="ls remefs://daily"
reme shell cmd="grep -n TODO remefs://daily/*.md | head -n 3"
reme shell <<'SH'
for note in remefs://daily/*.md; do
  echo "$note"
  sed -n '1,2p' "$note"
done
SH
```

Quoting `'SH'` preserves variables for ReMe. These commands read the two [quick start](./quick_start.md) notes.

## Patch a line

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/mon.md
@@
-TODO trace message 42
+DONE trace message 42
*** End Patch
PATCH
reme shell cmd="cat remefs://daily/mon.md"
```

The original line changes after the first patch. Read it again before retrying. For an existing image, use `reme view_image path=remefs://resource/trace.png`. See the [user Skill](./reference/skills.md) for supported commands.
