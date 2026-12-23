# Storage backends

To move notes to SQLite, SSH or SFTP, see [switching built-in storage](../file_system.md). If another system already holds your files, implement a Storage backend so Shell and Python can use the same workspace paths.

![The file system checks the URI and passes a root-relative path to Storage. Reading takes three methods. Index snapshots require additional write guarantees.](../../figure/reme5/storage.svg)

[Install ReMe](./index.md#install), skipping Auto Finance. The first exercise changes configuration and the second adds a Python backend. They can run independently.

## What do the three names mean? {#binding}

Follow the file system to its storage instance, then to the implementation behind it. This optional example uses SQLite. You can [skip to the plugin](#readonly).

Save the following configuration as `notes.yaml`.

```yaml
extends: file_system
components:
  storage:
    notes: {backend: sqlite}
  file_system:
    default: {storage: notes}
```

Read from the bottom. File system `default` selects storage instance `notes`, which uses the `sqlite` implementation. Rename both the definition and reference together. Switching the configuration does not move files.

```bash
reme start config=notes.yaml workspace_dir=.reme-demo-sqlite
```

In another terminal, [create the sample notes](../quick_start.md#notes) in this fresh workspace. The path remains `remefs://project/mailer/mon.md`. Stop this demo service before continuing.

## Serve one read-only file {#readonly}

Expose `remefs://project/hello.md` from an immutable in-memory catalog. Use an isolated Python 3.11+ environment with ReMe installed. Run the following outside the checkout.

```bash
mkdir -p catalog-example/catalog_demo
cd catalog-example
```

Save the implementation below in `catalog_demo/__init__.py`. Stand in for a remote document library with one directory and one fixed file. Check three operations.

| User action | Method | Expected result |
| --- | --- | --- |
| `stat remefs://project/hello.md` | `stat` | File type, size and version |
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

`stat` returns metadata for the requested path. `iterdir` yields direct children only. `read_bytes` yields byte chunks. A fixed `v1` works for this immutable example. Change the version when real content changes. Storage receives a root-relative `BackendPath`. Keep symlinks and object keys within the configured root, and release connections and cursors on cancellation.

## Register and verify {#verify}

Create `catalog_demo/plugin.yaml` in the same package. Only applications that enable the plugin register its backend.

```yaml
backends:
  catalog_demo: catalog_demo:CatalogStorage
```

Create `pyproject.toml` one level above the package.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-catalog-demo"
version = "0.1.0"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
catalog-demo = "catalog_demo"

[tool.setuptools]
packages = ["catalog_demo"]

[tool.setuptools.package-data]
catalog_demo = ["plugin.yaml"]
```

Next to `pyproject.toml`, create `catalog.yaml`. This read-only example exposes Shell, Python and diagnostics and disables index maintenance jobs that would need to write snapshots.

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

Install and start the example from that directory. Before publishing, install the built wheel in a clean environment and check that it includes the manifest.

```bash
python -m pip install .
reme plugins validate catalog-demo
reme start config=catalog.yaml workspace_dir=.reme-demo-catalog
```

In another terminal, the first command should list the file and the second should print `Hello from storage`. The write should fail. Read the file again to check its contents are unchanged.

```bash
reme shell cmd="ls remefs://project"
reme shell cmd="cat remefs://project/hello.md"
reme shell cmd="echo changed > remefs://project/hello.md"
reme python <<'PY'
print(reme.cat("remefs://project/hello.md").text.strip())
PY
```

Expect `path is not authorized` on the third command. Python should still print `Hello from storage`. Stop the service with Ctrl+C.

**Can list but cannot read?** Check the file type from `stat`, then the bytes yielded by `read_bytes`. If old files appear, verify the service address and `storage: notes`.

For the [wheel check](./testing.md#wheel), look for `catalog_demo/plugin.yaml` in the archive.

## What changes when you allow writes? {#snapshots}

Two people open version 1. One saves version 2. The other tries to save against version 1 and should see a conflict. Removing `read_only` alone cannot prevent lost updates. For an atomic conditional write, no one may change the file between the check and the write.

An index snapshot speeds up startup. Treat `head.bin` as the table of contents. Write pages first and publish the table last. Even after a crash, the original files must suffice to rebuild the index. Check the [snapshot implementation](../../../reme/components/index/snapshot.py) and [file system tests](../../../tests/unit/test_file_system.py).

| Goal | Contract | Verify |
| --- | --- | --- |
| Writable workspace | Startup needs `mkdir`. Implement `write_bytes`, `rename`, `unlink`, `rmdir`, `append_bytes` and `set_times` as needed. | Start with an empty directory. Check create conflicts, concurrent edits and reads after cancellation. |
| Conditional writes | Handle `WriteCondition` with `any`, `missing` or `version`. Return changed paths, version and atomicity in a `BackendMutationReceipt`. | A stale version leaves the original intact. Refresh both paths after a move. |
| Snapshots | Write the data pages, then create `head.bin` exclusively the first time. Later publications replace it atomically with a version condition. Cleanup deletes old pages by version. | Test consecutive publications, competing writers, restart recovery and rebuilds after a missing page. |

[BaseStorage](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py) infers supported operations from the methods you override. Declare actual guarantees in [StorageOperations](https://github.com/agentscope-ai/ReMe/blob/main/reme/schema/storage.py). Local checks versions optimistically. SQLite can check them atomically in a transaction. Atomic replacement alone does not make the version check and write a single transaction.

Once these checks pass, consider batching small reads. Preserve order and byte limits. Fall back to `read_bytes` when a batch cannot be served. See the [SQLite implementation](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/sqlite.py) and [index refresh](../memory_search.md#refresh).
