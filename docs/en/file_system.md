# Workspace and storage

Missing a note after opening a new terminal? Check which service you reached and where it stores notes. **The service’s workspace and storage settings determine where notes live.** Changing the client’s current directory leaves that workspace alone.

## Start with local files

After [installing ReMe](./installation.md), open a terminal where you want the demo data. If your demo service is already running, go straight to terminal two.

```bash
pwd
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

Note the directory printed by `pwd`. This command uses `.reme-shell-demo/mailer` under it. Omitting `workspace_dir` selects `.reme` under the launch directory.

Activate the same Python environment in terminal two. Check the service and list projects. A new workspace may have none.

```bash
reme health_check
reme shell cmd="ls remefs://project"
```

## Two ways to locate the same note

Take Tuesday’s [quick start note](./quick_start.md#notes). With the default Local backend you can open it in two ways.

| Where | Path |
| --- | --- |
| ReMe Shell, Python, MCP or HTTP | `remefs://project/mailer/tue.md` |
| Local editor, relative to the launch directory | `.reme-shell-demo/mailer/project/mailer/tue.md` |

The first `mailer` names the workspace and the second names the project. The project path stays the same in a differently named workspace. A local file named `a b.md` may appear as `a%20b.md`. Pass the [returned path](../../reme/schema/file_path.py) unchanged to the next tool.

## How Shell and Python share files

![Two tools sharing one file system](../figure/reme-filesystem-flow-animated.svg)

Create the [two sample notes](./quick_start.md#notes). Read Monday’s note in Shell and count its lines in Python. Both commands read the same file. The original has two lines.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').text.splitlines()))"
```

If the count is higher, look for `---` at the top. Adding tags puts extra lines in the file header.

## Directory access for external file tools

| What to keep | Directory | Body search? |
| --- | --- | --- |
| Team decisions and tests | `project/mailer/` | Yes |
| Progress from a conversation | `session/codex/s42/` | Yes |
| Preferences across projects | `global/` | Yes |
| Notes from a plugin | `plugin/auto-finance/` | Yes |
| Captured messages and images | `resource/` | Excluded |

Both [built-in presets](../../reme/builtin/config/file_system.yaml) allow external file tools to read and write in these five roots. Note search covers Markdown in the first four. Creating a folder alone does not [bind a repository](./project_memory.md).

- Read access does not guarantee writes. A read-only service allows `cat` but refuses edits. Check [permissions](./runtime.md) and [client file transfers](./integration.md#file-transfers).
- Leave captured records and their companion files under `resource/` intact. Changing line numbers can invalidate citations. When checking a citation pass its saved `generation` as `expected_generation` to Shell. Recheck the [source](./data_collection.md) on `source_expired`.

## Change storage

| Goal | Backend | Check first |
| --- | --- | --- |
| Edit notes as ordinary files | [Local](../../reme/components/storage/local.py) | Workspace access |
| Store notes in a local database | [SQLite](../../reme/components/storage/sqlite.py) | Access notes through ReMe |
| Store notes on a remote shell account | [SSH](../../reme/components/storage/ssh.py) | Login, shell and standard Unix tools |
| Use a file-transfer-only account | [SFTP](../../reme/components/storage/sftp.py) | Working SFTP and writable directory |

Stop the demo service with Ctrl+C in terminal one. Choose one tab. For remote storage, replace the login and path with your own and start with an existing empty directory.

::: code-group

```bash [Local]
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

```bash [SQLite]
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

```bash [SSH]
reme start config=file_system workspace_dir=.reme-shell-demo/ssh \
  components.storage.remote.backend=ssh \
  components.storage.remote.host=user@example.com \
  components.storage.remote.path=/srv/notes \
  components.file_system.default.storage=remote
```

```bash [SFTP]
reme start config=file_system workspace_dir=.reme-shell-demo/sftp \
  components.storage.remote.backend=sftp \
  components.storage.remote.host=user@example.com \
  components.storage.remote.path=/srv/notes \
  components.file_system.default.storage=remote
```

:::

The SQLite example stores notes in `storage/sqlite/notes.db` under the new workspace. Continue using `remefs://` paths without opening the database yourself.

**Changing backends does not migrate notes.** To find your Local notes again, stop SQLite and restart with the original settings from the original directory. For a few notes, download from the old service, upload to the new one and compare contents. For session state, see [Backup and recovery](./backup.md).

## Protect concurrent edits

For new files, `tee --create-only` prevents overwrites. For edits, read the version first and send it with the write. See [version checks in Python](./python.md#version).

## Where to go next

- <span id="edit-multiple-files-with-one-patch"></span>[Patch several notes](./memory_files.md#multiple)
- <span id="list-frontmatter"></span>[Inspect descriptions and tags](./memory_files.md#list-frontmatter)
- <span id="frontmatter"></span>[Edit frontmatter](./memory_files.md#frontmatter)
