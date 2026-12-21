# ReMe File System

Use `remefs://` for workspace paths. Copy URIs unchanged between tools, including into patch headers. For example, local storage maps `remefs://project/a%20b.md` to `project/a b.md` inside the service workspace.

## How Shell and Python share files

![Two tools sharing one file system](../figure/reme-filesystem-flow-animated.svg)

Organize notes under `project/<project-name>/`. The [quick start](./quick_start.md) creates two notes under `mailer`. Use Shell to read Monday’s note and Python to count the lines in the same file. Expect `2`.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').text.splitlines()))"
```

## The file_system preset

| Directory | Shell and Python | Purpose |
| --- | --- | --- |
| project | Read and write | A folder for each project. Markdown is indexed by default |
| resource | Read only | Authorized inputs. Use the upload interface to bring in files |

Job, service and invocation permissions narrow the allowed paths. Check the active preset and target directory before retrying a denied operation.

The `default` preset also indexes session overviews in `auto_memory/` and preferences in `global/`. Ordinary agents can read these records. Context Agents maintain them.

## Change storage

Stop the old service and try SQLite in a fresh workspace.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

Repeat the [note creation step](./quick_start.md#notes). The same paths work. Switching configuration does not migrate existing files. SSH and SFTP require a remote directory, credentials and network access. For example, define `components.storage.remote` with `backend: sftp`, `host: user@example.com` and `path: /srv/notes`. Set `components.file_system.default.storage` to `remote`.

## Protect concurrent edits

Read the version before editing and supply `expected_version` when writing. On conflict, reload and reconcile. For new files use `create_only=True`. See [Python](./python.md).
