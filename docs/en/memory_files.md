# Read and edit notes

<a id="read-and-edit-memory-files"></a>Record why email 42 arrived twice. Start with a draft, update one line after checking the server log, then add tags so you can find it later.

Start the [demo service](./file_system.md) and use terminal two. This exercise uses `project/mail-practice/` to keep the `mailer` notes for Shell and Python intact.

## 1. Create a draft {#draft}

```bash
reme shell <<'SH'
dir=remefs://project/mail-practice
mkdir -p "$dir"
cat <<'NOTE' | tee --create-only "$dir/draft.md"
Mail 42 arrived twice.
TODO check the server log
NOTE
SH
```

`mkdir -p` prepares the directory. `tee` displays the text and saves it. `--create-only` allows creation only. **If the file already exists, stop here.** Inspect it or choose an empty folder before continuing with edits and deletion.

```bash
reme shell cmd="cat remefs://project/mail-practice/draft.md"
```

```text
Mail 42 arrived twice.
TODO check the server log
```

## 2. Change one line {#patch}

The log confirms that the server accepted the request before the timeout. Apply a [patch](../../reme/steps/file_system/operations.py) to the second line. Keep the leading space on the unchanged first line. The `-` line identifies old text and the `+` line supplies its replacement.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-practice/draft.md
@@
 Mail 42 arrived twice.
-TODO check the server log
+DONE server accepted mail 42 before timeout
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mail-practice/draft.md"
```

The first line stays intact. The second now starts with `DONE`. On a second run the original `TODO` is gone. If a patch fails to match, read the file before changing its context lines.

## 3. Add a description and tags {#frontmatter}

Keep the story in the body. The section between two `---` lines at the top is called frontmatter. Add a description, tags and review status to the draft.

```bash
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=description value="Why mail 42 arrived twice"
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=memory_tags 'value=["mail","retry"]'
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=review 'value={"done":true,"attempts":2}'
```

[`update_frontmatter`](../../reme/steps/file_system/update_frontmatter.py) updates one top-level field in an existing file. It preserves the names and values of other fields and the Markdown body, adding a header if needed. Submitting the same value again returns `changed=false` and leaves the file’s `version` unchanged.

| Goal | What to watch for |
| --- | --- |
| Add a tag | Send the complete list including existing tags. `[]` clears it |
| Make tags searchable | Use an array of strings in `memory_tags` by default. `tags` is a separate field |
| Edit just the attempt count | Resubmit the whole `review` object. `review.attempts` is a literal key |
| Store booleans or text | `value=true` is boolean, `'value="true"'` is text. `value=null` retains the field |

## 4. Inspect the directory at a glance {#list-frontmatter}

```bash
reme list_frontmatter path=remefs://project/mail-practice
```

Find `draft.md` in `items`. Its `frontmatter` should contain these values.

```json
{
  "description": "Why mail 42 arrived twice",
  "memory_tags": ["mail", "retry"],
  "review": {"done": true, "attempts": 2}
}
```

[This command](../../reme/steps/file_system/list_frontmatter.py) reads files directly. It lists readable Markdown in this directory only, sorted by path, without bodies. Supply a file path to inspect just one note. An empty `frontmatter` object can indicate a missing or malformed header. Use `cat` to inspect the full file.

New tags appear here immediately. [Tag search](./memory_search.md#tags) needs an index refresh. Keep the project’s `SUMMARY.md` free of frontmatter and tag sibling notes instead.

## 5. Rename and delete

```bash
reme shell cmd="ls remefs://project/mail-practice"
```

Before renaming, confirm there is no `incident.md` in the directory. Ordinary patches may overwrite the destination. This example also clarifies the first sentence.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-practice/draft.md
*** Move to: remefs://project/mail-practice/incident.md
@@
-Mail 42 arrived twice.
+Mail 42 arrived twice after a timeout.
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mail-practice/incident.md"
```

Place `Move to` immediately after `Update File` and include at least one change block. Read back the new file and verify the description, tags and `DONE` line.

::: details Optional · Remove the practice file

Run this only after confirming the file contains your disposable practice data. The directory listing should no longer include `incident.md`.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Delete File: remefs://project/mail-practice/incident.md
*** End Patch
PATCH
reme shell cmd="ls remefs://project/mail-practice"
```

:::

## Edit several files together {#multiple}

::: details Optional · Update one note and create another

Use the patch from the [tool description](https://reme.agentscope.io/en/prompts#tool/apply_patch) in a separate practice directory. Copy Monday’s [quick start note](./quick_start.md#notes) first. Stop if the directory exists or the copy fails. The next step uses `Add File`, which can overwrite an existing file.

```bash
reme shell <<'SH'
src=remefs://project/mailer
dst=remefs://project/mail-patch
mkdir "$dst" && cp "$src/mon.md" "$dst/mon.md"
SH
```

Mark the investigation complete and save the retry test in a separate note.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-patch/mon.md
@@
 Mail 42 arrived twice after a timeout.
-TODO trace message 42
+DONE trace message 42
*** Add File: remefs://project/mail-patch/retry.md
+# Retry
+TODO test retry with the same message ID
*** End Patch
PATCH
```

:::

[Patches run in order](../../reme/components/file_system/runtime/operations.py). If the second edit fails, the first may already be saved. Read back each file and retry only unfinished changes. For concurrent edits use [Python version checks](./python.md#version).

A background [Context Agent](./context_agent.md) patches Markdown bodies only. It can update an existing `SUMMARY.md`. New or moved topic notes require an unused destination.
