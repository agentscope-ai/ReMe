# Workspace and storage

**The service selects its workspace and storage at startup.** The workspace holds notes, project bindings and processing progress. With the default Local storage, notes are Markdown files in that directory. Changing the client terminal’s directory leaves the service pointing at the same data.

## Start with local files

After [installing ReMe](./installation.md), start the file service in the directory where you want your notes. If it’s already running, skip to terminal 2.

```bash
reme start config=file_system
```

The workspace defaults to `.reme` under the launch directory. Set `workspace.root` at startup to choose another directory.

Only one running ReMe application can own a workspace. The service, embedded Python applications, `reme run` and independent Tasks opening Local storage all take the same lock. While the service is running, use `reme shell` or connect over HTTP or MCP. To run an independent instance, choose another `workspace.root`. Leave `.reme.lock` in place. The operating system releases the lock when the owner exits.

In terminal 2, check the service and list projects. A new workspace may have none.

```bash
reme health_check
reme shell cmd="ls remefs://project"
```

<a id="two-ways-to-locate-the-same-note"></a>

## Two ways to locate the same note {#paths}

Take Tuesday’s [quick start note](./quick_start.md#notes). With the default Local backend you can open it in two ways.

| Where | Path |
| --- | --- |
| ReMe Shell, Python, MCP or HTTP | `remefs://project/mailer/tue.md` |
| Local editor, relative to the launch directory | `.reme/project/mailer/tue.md` |

The `remefs://` path stays the same when the workspace moves. A local file named `a b.md` may appear as `a%20b.md`. Pass the [returned path](../../reme/core/schema/file_path.py) unchanged to the next tool.

## How Shell and Python share files

![Two tools sharing one file system](../figure/reme-filesystem-flow-animated.svg)

Create the [two sample notes](./quick_start.md#notes). Read Monday’s note in Shell and count its lines in Python. Both commands read the same file. The original has two lines.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme python code="print(len(reme.cat('remefs://project/mailer/mon.md').splitlines()))"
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
- Leave session records and their companion files under `resource/` intact. Edits can shift cited line numbers. Shell reads current contents. Context Agents verify evidence for their active Inbox batch.

## Change storage

| Goal | Backend | Check first |
| --- | --- | --- |
| Edit notes as ordinary files | [Local](../../reme/plugins/file_system/components/storage/local.py) | Workspace access |
| Store notes in a local database | [SQLite](../../reme/plugins/file_system/components/storage/sqlite.py) | Access notes through ReMe |
| Store notes on a remote shell account | [SSH](../../reme/plugins/file_system/components/storage/ssh.py) | Login, shell and standard Unix tools |
| Use a file-transfer-only account | [SFTP](../../reme/plugins/file_system/components/storage/sftp.py) | Working SFTP and writable directory |

Stop the current service and choose a [storage example](./installation.md#storage). SSH and SFTP require the `core` dependencies and an existing writable remote directory. The SQLite example stores the `notes` database at `storage/sqlite/notes.db` in the new workspace.

Each backend uses its configured location. Use [download and upload](./integration.md#file-transfers) to transfer individual files.

## Permissions when saving files {#permissions}

On Local, SSH and SFTP backends that support POSIX permissions, ReMe preserves ordinary read, write and execute permissions when editing an existing file. For example, group members can still read a shared report after you edit its title. New files and temporary files default to owner-only access. SQLite notes have no individual operating system permissions.

ReMe replaces the original file when saving. It restores owner permissions only when the replacement has the same owner. Restoring group and other permissions also requires the same group. ReMe omits special permission bits. If permission restoration fails after the content has been written, check the file in `changed_paths` before retrying an append.

To replace an existing file with `apply_patch`, `update_frontmatter` or an upload, the service account also needs write access to that file.

## Protect concurrent edits

Use `set -C && echo hello > FILE` to create a file. Use `apply_patch` to match existing text when editing. On conflict, reread and merge the latest contents. See [editing from Python](./python.md#edits).

On Local, if someone moves the folder containing your note during a save, ReMe stops the pending write with `file_conflict`, even if someone creates another folder at the old path. Locate the note and read its current contents before deciding whether to save again.

SFTP timestamps can have one-second precision. When remote metadata cannot reliably identify changes, ReMe reopens the file after a complete read and compares content hashes. A mismatch returns `file_conflict` and leaves copy and redirection targets intact. These extra reads and conditional write checks count toward `max_total_read_bytes`. The same budget applies when Local needs to read the file to check a conditional write. Another process can still write between the last check and the commit.

During an SSH or SFTP upload, the same instance returns `file_conflict` if you try to move the destination folder or one of its parents. Retry the move once the upload finishes or cancellation cleanup completes. Unrelated folders remain available.

SFTP stages each write in a private directory next to the destination. ReMe sets the final permissions there, closes the file and then renames it into place. The remote account needs permission to create and remove this directory.

If the error details contain `cleanup_failed=true`, a temporary file or directory may remain on the server. The current instance keeps it hidden. Have an administrator check the remote folder before restarting. User files can share the same prefix.

## Check what changed after an error

Inspect `changed_paths` first. A committed append stays listed even if a later check fails. A completed move lists both paths. Read the file before retrying to avoid duplicate appends.

After an upload timeout, check `files_copied` and `bytes_copied`. For a 9-byte file, a timeout before the write reports 0 files and 0 bytes. A timeout after a confirmed write reports 1 file and 9 bytes. Directory uploads count each committed file once and track skipped files separately. If the client received no server receipt and reports `outcome=unknown`, check the destination first.

## Where to go next

- <span id="edit-multiple-files-with-one-patch"></span>[Patch several notes](./memory_files.md#multiple)
- <span id="list-frontmatter"></span>[Inspect descriptions and tags](./memory_files.md#list-frontmatter)
- <span id="frontmatter"></span>[Edit frontmatter](./memory_files.md#frontmatter)
