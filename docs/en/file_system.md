# Memory file system

`remefs://daily/mon.md` belongs to the service workspace. Local storage maps it to `daily/mon.md` inside that workspace. The client may be on a different machine.

## How Shell and Python share files

![Two tools sharing one file system](../figure/reme-filesystem-flow-animated.svg)

## The file_system preset

| Directory | Shell and Python | Purpose |
| --- | --- | --- |
| daily, digest | Read and write | Notes and summaries. Markdown is indexed by default |
| project | Read and write | Project files outside the base preset’s default search roots |
| resource | Read only | Authorized inputs. Use the upload interface to bring in files |

Job, service and invocation permissions narrow the allowed paths. Check the active preset and target directory before retrying a denied operation.

## Change storage

Stop the old service and try SQLite in a fresh workspace.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite components.file_system.default.storage=notes
```

Repeat the [note creation step](./quick_start.md#notes). The same paths work. Switching configuration does not migrate existing files. SSH and SFTP require a remote directory, credentials and network access. See [file_system.yaml](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml) for connection options.

## Protect concurrent edits

Read the version before editing and supply `expected_version` when writing. On conflict, reload and reconcile. For new files use `create_only=True`. See [Python](./python.md).
