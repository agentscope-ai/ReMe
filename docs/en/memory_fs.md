# Memory file system

How can Python read a note that Shell just wrote? Both use the same `remefs://` path. The service checks access and reads or writes through the configured storage backend. For workspace setup and access limits, use the [file service guide](./file_system.md). To change a note safely, follow [Edit memory files](./memory_files.md#draft).

## Three ways to find a note

Imagine a decision recorded in `remefs://project/mailer/retry.md`. The example shows its contents. You can follow the rest of this guide without creating it.

```markdown
---
description: Retry policy for outbound email
memory_tags: [mail, retry]
---
Keep one retry until we verify deduplication.
See the [server record](./tue.md).
```

The [Markdown parser](../../reme/plugins/file_system/documents/markdown.py) separates the body from the header. [Text search](./indexes/full_text.md) uses the body. [Tag filters](./indexes/tags.md) use `memory_tags`. The [link index](./indexes/links.md) resolves `./tue.md` relative to this note so you can also find incoming links.

## From a logical path to a stored file

After [creating the two sample notes](./quick_start.md#notes), read the first line of Tuesday’s note.

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
```

1. **Parse the path.** [RemePath](../../reme/core/schema/file_path.py) identifies the components under `remefs://`. Here `project` is a workspace directory. The service selects the workspace at startup. Changing the client’s current directory has no effect on this read.
2. **Check access.** The [file Step](../../reme/plugins/file_system/steps/base.py) determines the request scope. [ScopedFileOps](../../reme/plugins/file_system/runtime/files.py) checks the operation and path before accessing storage. A caller allowed to read a note may still lack permission to redirect output into its directory.
3. **Read the bytes.** [FileSystem](../../reme/plugins/file_system/components/file_system/service.py) uses the configured Storage. With default Local settings and the tutorial workspace, the file is `.reme/project/mailer/tue.md` relative to the service launch directory.

| Backend | Where the path resolves | How it works |
| --- | --- | --- |
| [Local](../../reme/plugins/file_system/components/storage/local.py) | Under the local storage root | Uses OS file operations. You can open the file in an editor |
| [SQLite](../../reme/plugins/file_system/components/storage/sqlite.py) | In a database | Reads file contents and metadata through database operations |
| [SSH](../../reme/plugins/file_system/components/storage/ssh.py) | Under a configured remote directory | Runs remote file operations over SSH |
| [SFTP](../../reme/plugins/file_system/components/storage/sftp.py) | Under a configured remote directory | Uses the SFTP subsystem |

The same path shares data only when it points to the same storage. Switching backends leaves existing notes in place. See [Workspace and storage](./file_system.md).

## Concurrent reads and writes on Local

Two agents editing the same note face two different risks.

- **Complete reads and writes.** Local finishes a temporary file in the same directory and atomically replaces the original. It checks the open file against the path and reports `file_conflict` if they diverge during a read.
- **Concurrent edits.** Use `set -C` and `>` for exclusive creation. An ordinary overwrite ignores earlier reads. Match the original text in a patch and reread and merge on conflict. On SFTP, other processes can write between the check and commit.

This is optimistic concurrency control for one file. Earlier writes can survive a later failure in the same script. See `_read_small`, `_verify_read` and `write_bytes` in [LocalStorage](../../reme/plugins/file_system/components/storage/local.py) and the [write operations](../../reme/plugins/file_system/components/file_system/operations.py).

## What does Rust accelerate in a small-file search?

**Reduce I/O scheduling overhead.** For a full scan, the [file access layer](../../reme/plugins/file_system/runtime/files.py) authorizes each path before grouping up to 32 small files with a combined limit of 64 KiB. The remaining read budget can reduce this further. [Storage](../../reme/plugins/file_system/components/storage/base.py) schedules the group together. Local still opens each file individually. SQLite also supports this interface. For large files or backends without bulk reads, the [text reader](../../reme/plugins/file_system/runtime/text.py) can stream individual files.

**Stream text through the Rust matcher.** The [shell](../../reme/plugins/file_system/components/file_system/shell/compute.py) selects the search strategy. The [engine driver](../../reme/plugins/file_system/components/file_system/engine.py) passes data with file boundaries to the [Rust matcher](../../rust/src/ops/search/matcher.rs). Each hit retains its source file and line number. Different storage backends share this computation.

When you need a single piece of evidence, stopping early can save more work than batching. Next, [add head to a search](./shell_engine.md) and compare the reads in the [small-file test](../../tests/unit/test_shell_batching.py).
