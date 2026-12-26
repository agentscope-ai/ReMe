# Storage backends

For [SQLite, SSH or SFTP](../file_system.md), change the configuration. For another document store, implement a Storage backend to keep the same Shell and Python paths.

![The file system checks the URI and passes a root-relative path to Storage. Reading takes three methods. Index snapshots require additional write guarantees.](../../figure/reme5/storage.svg)

Use the [development environment](../developers.md#next). Try the SQLite configuration first or [skip to the read-only plugin](#readonly).

## What do the three names mean? {#binding}

Save this as `notes.yaml`.

```yaml
extends: file_system
components:
  storage:
    notes: {backend: sqlite}
  file_system:
    default: {storage: notes}
```

The `default` file system uses storage instance `notes`, backed by `sqlite`. Rename `notes` in both places. Switching configuration leaves old data in place.

```bash
reme start config=notes.yaml workspace_dir=.reme-demo-sqlite
```

In another terminal, [create the sample notes](../quick_start.md#notes) in this fresh workspace. The path remains `remefs://project/mailer/mon.md`. Stop this demo service before continuing.

## Serve one read-only file {#readonly}

Outside the repository, create a sample project that serves a read-only `remefs://project/hello.md`.

```bash
mkdir -p catalog-example/catalog_demo
cd catalog-example
```

Implement these three methods in `catalog_demo/__init__.py`.

| User action | Method | Expected result |
| --- | --- | --- |
| `stat --json remefs://project/hello.md` | `stat` | File type, size and version |
| `ls remefs://project` | `iterdir` | Only the direct child `hello.md` |
| `cat remefs://project/hello.md` | `read_bytes` | File bytes, in order |

```python
from reme.components.storage import BaseStorage
from reme.schema.file_path import BackendPath
from reme.schema.file_system_error import FileSystemError
from reme.schema.storage import BackendFileInfo

ROOT = BackendPath()
PROJECT = ROOT.child("project")
NOTE = PROJECT.child("hello.md")
CONTENT = b"Hello from storage\n"


class CatalogStorage(BaseStorage):
    async def stat(self, path):
        if path in (ROOT, PROJECT):
            return BackendFileInfo(path, "directory", None, None, None)
        if path == NOTE:
            return BackendFileInfo(path, "file", len(CONTENT), None, "v1")
        raise FileSystemError("not_found", str(path))

    async def iterdir(self, path):
        if (await self.stat(path)).kind != "directory":
            raise FileSystemError("not_directory", str(path))
        yield await self.stat(PROJECT if path == ROOT else NOTE)

    async def read_bytes(self, path):
        if (await self.stat(path)).kind != "file":
            raise FileSystemError("is_directory", str(path))
        yield CONTENT
```

Use a constant `v1` only for immutable data. Change the version whenever content changes. A `BackendPath` is relative to the storage root. Keep symlinks and object key mappings within that root, and release connections and cursors on cancellation.

For names from external storage, use `listed_child(parent, name)` from `reme.schema.storage` in `iterdir`. If it returns an `UnsupportedEntry`, yield that item and continue. This lets index scans skip a single name while ordinary listings report a path error. Let directory read errors propagate.

## Register and verify {#verify}

Create `catalog_demo/plugin.yaml`. Registration is local to applications that enable the plugin.

```yaml
backends:
  catalog_demo: catalog_demo:CatalogStorage
```

Create `pyproject.toml` in `catalog-example/`.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-catalog-demo"
version = "0.1"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
catalog-demo = "catalog_demo"

[tool.setuptools]
packages = ["catalog_demo"]

[tool.setuptools.package-data]
catalog_demo = ["plugin.yaml"]
```

Save `catalog.yaml` beside it. The read-only example disables snapshot maintenance and exposes Shell, Python and diagnostic commands.

```yaml
extends: file_system
plugins: [catalog-demo]
service:
  jobs: [health_check, help, shell, python]
components:
  storage:
    notes: {backend: catalog_demo}
  file_system:
    default: {storage: notes, read_only: true}
jobs:
  refresh_indexes: {enabled: false}
  reconcile_indexes: {enabled: false}
```

Install and start the service. Before publishing, [check the wheel](./testing.md#wheel) for `catalog_demo/plugin.yaml`.

```bash
pip install .
reme plugins validate catalog-demo
reme start config=catalog.yaml workspace_dir=.reme-demo-catalog
```

In terminal two, confirm that you can list `hello.md` and read `Hello from storage`.

```bash
reme shell cmd="ls remefs://project"
reme shell cmd="cat remefs://project/hello.md"
```

This write should return `path is not authorized`.

```bash
reme shell cmd="echo changed > remefs://project/hello.md"
```

Read again with Python to verify the content is unchanged. Stop the service with Ctrl+C.

```bash
reme python <<'PY'
print(reme.cat("remefs://project/hello.md").strip())
PY
```

If listing works but reading fails, check the file type reported by `stat` and the chunks from `read_bytes`. For unexpected content, check the service address and `storage: notes`.

## What changes when you allow writes? {#snapshots}

Two people open version 1. One saves version 2. The other tries to save against version 1 and should see a conflict. Removing `read_only` alone cannot prevent lost updates. For an atomic conditional write, no one may change the file between the check and the write.

An index snapshot speeds up startup. Treat `head.bin` as the table of contents. Write pages first and publish the table last. Even after a crash, the original files must suffice to rebuild the index. Check the [snapshot implementation](../../../reme/components/index/snapshot.py) and [file system tests](../../../tests/unit/test_file_system.py).

| Goal | Contract | Verify |
| --- | --- | --- |
| Writable workspace | Startup needs `mkdir`. Implement `write_bytes`, `rename`, `unlink`, `rmdir`, `append_bytes` and `set_times` as needed. | Start with an empty directory. Check create conflicts, concurrent edits and reads after cancellation. |
| Conditional writes | Handle `WriteCondition` modes `any`, `missing` and `version`. With `require_writable=True`, also check write access before replacing an existing file. For example, `WriteCondition("version", token, require_writable=True)` requires both checks. Return changed paths, version and atomicity in a `BackendMutationReceipt`. | A stale version leaves the original intact. Refresh both paths after a move. |
| Snapshots | Write the data pages, then create `head.bin` exclusively the first time. Later publications replace it atomically with a version condition. Cleanup deletes old pages by version. | Test consecutive publications, competing writers, restart recovery and rebuilds after a missing page. |

[BaseStorage](../../../reme/components/storage/base.py) infers supported operations from the methods you override. Declare actual guarantees in [StorageOperations](../../../reme/schema/storage.py). Local checks versions optimistically. SQLite can check them atomically in a transaction. Atomic replacement alone does not make the version check and write a single transaction.

Once these checks pass, consider batching small reads. Preserve order and byte limits. Fall back to `read_bytes` when a batch cannot be served. See the [SQLite implementation](../../../reme/components/storage/sqlite.py) and [index refresh](../memory_search.md#refresh).
