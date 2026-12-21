# ReMe File System

Use `remefs://` for workspace paths. Copy URIs unchanged between tools, including into patch headers. For example, local storage maps `remefs://project/a%20b.md` to `project/a b.md` inside the service workspace.

## How Shell and Python share files

![Two tools sharing one file system](../figure/reme-filesystem-flow-animated.svg)

Organize notes under `project/<project-name>/`. The [quick start](./quick_start.md) creates two notes under `mailer`. Use Shell to read Monday’s note and Python to count the lines in the same file. Expect `2`.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').text.splitlines()))"
```

## Directory access for external file tools

| Default directory | `file_system` | `default` |
| --- | --- | --- |
| `project/` | Read and write | Read and write |
| `resource/` | Read and write | Read and write |
| `auto_memory/`, `global/` | No access | Read and write |

Shell, Python, patches, metadata, images and transfers share these directory roots. Upload writes files. Download, image preview and `list_notes` are read-only. `update_frontmatter` edits the YAML header of an existing Markdown file. The service, Job, invocation and storage can narrow access. Local transfers require a separate disk grant. [Context Agents](./context_agent.md) maintain notes only within the assigned directory.

Both presets index project notes. The `default` preset also indexes session and global notes. Neither indexes `resource/` as notes. Editing captured session JSONL or its metadata can invalidate citations and interrupt collection or pending batches. To verify a saved citation, pass its generation as `expected_generation` to Shell. A stale citation returns `source_expired`. Direct file operations can omit this parameter.

## Edit multiple files with one patch

Start with the [original quick start notes](./quick_start.md#notes). This patch marks Monday’s task as done and writes a new note called `retry.md`. Use a demo workspace because `Add File` can overwrite an existing file in full editing mode.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/mon.md
@@
 Mail 42 arrived twice after a timeout.
-TODO trace message 42
+DONE trace message 42
*** Add File: remefs://project/mailer/retry.md
+# Retry
+TODO test retry with the same message ID
*** End Patch
PATCH
```

For a tool call, pass everything from `*** Begin Patch` through `*** End Patch` in `patch`. Preserve leading spaces, `-` and `+`. To move a file, put `*** Move to: destination` immediately after `*** Update File` and include at least one hunk. To delete a file, use `*** Delete File: path` without a body.

[Context Agents](./context_agent.md) use patches for Markdown body text only. Omit the YAML header. Patches can update the body of `OVERVIEW.md`. New and moved detail notes require unused destinations.

Edits run in order. Earlier successful changes remain if a later edit fails. Reread affected files before retrying.

## List notes in a directory {#list-notes}

Before adding a note, use `list_notes` to find an existing one on the same topic. Open the relevant notes using their returned `path`. The tool reads each visible `.md` file in chunks until the header ends or the first line of content rules out a header. Results include `OVERVIEW.md`. It skips subdirectories and works before the index refreshes.

Start with the two [quick start notes](./quick_start.md#notes). Suppose `mon.md` has the following header and `tue.md` is unchanged.

```yaml
---
name: Mail delivery
description: Message 42 arrived twice after a timeout.
---
```

```bash
reme list_notes path=remefs://project/mailer
```

The result is sorted by path.

```json
{
  "items": [
    {
      "path": "remefs://project/mailer/mon.md",
      "name": "Mail delivery",
      "description": "Message 42 arrived twice after a timeout."
    },
    {"path": "remefs://project/mailer/tue.md", "name": "tue.md", "description": ""}
  ]
}
```

`name` and `description` come from string fields in the [YAML header](#frontmatter). A missing name defaults to the filename and a missing description to an empty string. A directory with no notes returns an empty `items` array. The result omits bodies and other fields.

## Customize Markdown front matter {#frontmatter}

`update_frontmatter` adds or replaces one top-level field in an existing `.md` file. It creates the YAML header if needed and preserves the body and other fields. Choose your own field name for `key` and pass any JSON value as `value`.

Both commands use the example field `my_key`. The first writes a string. The second replaces it with an object. Substitute your own field name and value.

```bash
reme update_frontmatter path=remefs://project/mailer/mon.md key=my_key value=my_value
reme update_frontmatter path=remefs://project/mailer/mon.md key=my_key 'value={"count":2,"done":true}'
```

- Dots in `key` are literal. To edit one entry in an object, read the current value and submit the complete object. Arrays are also replaced in full.
- In the CLI, `value=true` writes a boolean, `'value="true"'` writes a string, and `value=null` keeps the key with a null value.
- The result reports whether the file changed (`changed`) and its current `version`. For shared notes, pass the version you read as `expected_version`. Reread on conflict.
- Read custom fields from the file. The [tag index](./indexes/tags.md) reads only the configured tag field. System overviews protect identity and source fields and require a string summary.

## Change storage

Stop the old service and try SQLite in a fresh workspace.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

Repeat the [note creation step](./quick_start.md#notes). The same paths work. Switching configuration does not migrate existing files. SSH and SFTP require a remote directory, credentials and network access. For example, define `components.storage.remote` with `backend: sftp`, `host: user@example.com` and `path: /srv/notes`. Set `components.file_system.default.storage` to `remote`.

## Protect concurrent edits

Read the version before editing and supply `expected_version` when writing. On conflict, reload and reconcile. For new files use `create_only=True`. See [Python](./python.md).
