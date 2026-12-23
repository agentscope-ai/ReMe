# Memory file system

A project note can be edited by hand, checked with Shell and summarized with Python. All three work from **the same workspace file**. ReMe identifies the file by a logical path, checks access in the service and delegates I/O to the selected storage backend.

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

| Question | Evidence in the file | Mechanism |
| --- | --- | --- |
| What did we decide? | The body says to keep one retry | The [full-text index](./indexes/full_text.md) finds passages |
| Which notes discuss retries? | The YAML header contains `memory_tags` | The [tag index](./indexes/tags.md) filters by `retry` |
| What supports the decision? | A relative link points to `tue.md` in the same folder | The [link graph](./indexes/links.md) records the reference |

The [Markdown parser](../../reme/components/index/markdown.py) separates metadata from the body. The [link resolver](../../reme/components/index/resolver.py) interprets relative paths from the source note. A direct read sees a completed write immediately. Indexes need time to process the change. An ordinary note also stays out of `list_context`, which reads [summaries in recognized directories](./indexes/context.md).

## From a logical path to a stored file

After [creating the two sample notes](./quick_start.md#notes), read the first line of Tuesday’s note.

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

```text
The server accepted mail 42 before the client timed out.
```

1. **Parse the path.** [RemePath](../../reme/schema/file_path.py) identifies the components under `remefs://`. Here `project` is a workspace directory. The service selects the workspace at startup. Changing the client’s current directory has no effect on this read.
2. **Check access.** The [file Step](../../reme/steps/file_system/_base.py) determines the request scope. [ScopedFileOps](../../reme/components/file_system/runtime/files.py) checks the operation and path before accessing storage. A caller allowed to read a note may still lack permission to redirect output into its directory.
3. **Read the bytes.** [FileSystem](../../reme/components/file_system/service.py) uses the configured Storage. With default Local settings and the tutorial workspace, the file is `.reme-shell-demo/mailer/project/mailer/tue.md` relative to the service launch directory.

| Backend | Where the path resolves | How it works |
| --- | --- | --- |
| [Local](../../reme/components/storage/local.py) | Under the local storage root | Uses OS file operations. You can open the file in an editor |
| [SQLite](../../reme/components/storage/sqlite.py) | In a database | Reads file contents and metadata through database operations |
| [SSH](../../reme/components/storage/ssh.py) | Under a configured remote directory | Runs remote file operations over SSH |
| [SFTP](../../reme/components/storage/sftp.py) | Under a configured remote directory | Uses the SFTP subsystem |

A shared path convention does not migrate data between backends. To share a newly written note, connect both agents to the same service with the appropriate access. See [Workspace and storage](./file_system.md) for configuration examples.

## Concurrent reads and writes on Local

Suppose two agents read the same retry policy. One saves a new decision while the other still holds the old version. Two separate questions matter.

- **Can readers see a partially written replacement?** Local writes and syncs a temporary file in the destination directory before replacing the target atomically. It enumerates directories in batches and guards against following symbolic links. After a read, it checks the open file and the current path against the original version. A detected change produces `file_conflict`.
- **Can the second writer overwrite the first decision?** Atomic replacement alone cannot tell whether a writer relied on stale data. Supply the original `expected_version` to have Local check the condition before writing and again before publication. On conflict, reread and merge. Use `create_only` when the target must be new.

This is optimistic concurrency control for one file. Earlier writes can survive a later failure in the same script. See `_read_small`, `_verify_read` and `write_bytes` in [LocalStorage](../../reme/components/storage/local.py) and the [write operations](../../reme/components/file_system/runtime/operations.py).

## What does Rust accelerate in a small-file search?

When `rg` scans a directory, the service selects authorized files and passes their contents to Rust. Two optimizations apply at different stages.

**Reduce I/O scheduling overhead.** For a full scan, the [file access layer](../../reme/components/file_system/runtime/files.py) authorizes each path before grouping up to 32 small files with a combined limit of 64 KiB. The remaining read budget can reduce this further. [Storage](../../reme/components/storage/base.py) schedules the group together. Local still opens each file individually. SQLite also supports this interface. For large files or backends without bulk reads, the [text reader](../../reme/components/file_system/runtime/text.py) can stream individual files.

**Stream text through the Rust matcher.** The [shell](../../reme/components/file_system/shell/compute.py) selects the search strategy. The [engine driver](../../reme/components/file_system/runtime/engine.py) passes data with file boundaries to the [Rust matcher](../../rust/src/ops/search/matcher.rs). Each hit retains its source file and line number. Different storage backends share this computation.

When you need a single piece of evidence, stopping early can save more work than batching. Next, [add head to a search](./shell_engine.md) and compare the reads in the [small-file test](../../tests/unit/test_shell_batching.py).
