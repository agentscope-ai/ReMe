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
    notes:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: notes
```

The `default` file system uses storage instance `notes`, backed by `sqlite`. Rename `notes` in both places. Switching configuration leaves old data in place.

```bash
reme start config=notes.yaml workspace.root=.reme-demo-sqlite
```

In another terminal, [create the sample notes](../quick_start.md#notes) in this fresh workspace. The path remains `remefs://project/mailer/mon.md`. Stop this demo service before continuing.

## Serve one read-only file {#readonly}

Outside the repository, create a sample project that serves a read-only `remefs://project/hello.md`.

```bash
mkdir -p catalog-example/catalog_demo/components
cd catalog-example
touch catalog_demo/__init__.py catalog_demo/components/__init__.py
```

Implement these three methods in `catalog_demo/components/catalog.py`.

| User action | Method | Expected result |
| --- | --- | --- |
| `stat -c '%F %s' remefs://project/hello.md` | `stat` | File type and byte count |
| `ls remefs://project` | `iterdir` | Only the direct child `hello.md` |
| `cat remefs://project/hello.md` | `read_bytes` | File bytes, in order |

```python
from reme.app import register
from reme.core.schema import BackendPath, FileSystemError
from reme.plugins.file_system.components.storage import BaseStorage
from reme.plugins.file_system.schema import FileStat

ROOT = BackendPath()
PROJECT = ROOT.child("project")
NOTE = PROJECT.child("hello.md")
CONTENT = b"Hello from storage\n"


@register("catalog_demo")
class CatalogStorage(BaseStorage):
    async def stat(self, path):
        if path in (ROOT, PROJECT):
            return FileStat(path, "directory")
        if path == NOTE:
            return FileStat(path, "file", size=len(CONTENT))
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

`FileStat[BackendPath]` uses a storage-relative path. Use integer nanoseconds for times and `None` for unknown attributes. Provide `change_token` only if it reliably detects changes. Otherwise readers compare content. Report `file_conflict` if the file changes during a read. Contain symlinks and object keys within the root and release connections and cursors on cancellation.

For names from external storage, use `listed_child(parent, name)` from `reme.plugins.file_system.schema.storage` in `iterdir`. If it returns an `UnsupportedEntry`, yield that item and continue. This lets index scans skip a single name while ordinary listings report a path error. Let directory read errors propagate.

## Register and verify {#verify}

Create `catalog_demo/plugin.yaml`. Registration is local to applications that enable the plugin.

```yaml
requires:
  - file-system
backends:
  - components.catalog
```

Create `pyproject.toml` in `catalog-example/`.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-catalog-demo"
version = "0.1"
dependencies = ["reme-ai>=0.5,<0.6"]

[project.entry-points."reme.plugins"]
catalog-demo = "catalog_demo"

[tool.setuptools]
packages = ["catalog_demo", "catalog_demo.components"]

[tool.setuptools.package-data]
catalog_demo = ["plugin.yaml"]
```

Save `catalog.yaml` alongside it. The example uses read-only storage and disables index maintenance.

```yaml
extends: file_system
plugins:
  - catalog-demo
components:
  storage:
    notes:
      backend: catalog_demo
  file_system:
    file-system.default:
      refs:
        storage: notes
      settings:
        read_only: true
jobs:
  file-system.refresh_indexes:
    enabled: false
  file-system.reconcile_indexes:
    enabled: false
```

Install and start the service. Before publishing, [check the wheel](./testing.md#wheel) for `catalog_demo/plugin.yaml`.

```bash
pip install .
reme config check config=catalog.yaml
reme start config=catalog.yaml workspace.root=.reme-demo-catalog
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

Two editors read the same file. One saves first. A protected write using the earlier token must detect the conflict. Claim atomic conditional writes only when the check and commit form one indivisible operation.

An index snapshot speeds up startup. Treat `head.bin` as the table of contents. Write pages first and publish the table last. Even after a crash, the original files must suffice to rebuild the index. Check the [snapshot implementation](../../../reme/plugins/file_system/components/index/snapshot.py) and [file system tests](../../../tests/unit/test_file_system.py).

| Goal | Contract | Verify |
| --- | --- | --- |
| Writable workspace | Startup needs `mkdir`. Implement `write_bytes`, `rename`, `unlink`, `rmdir`, `append_bytes` and `set_times` as needed. | Start with an empty directory. Check create conflicts, concurrent edits and reads after cancellation. |
| Conditional writes | Support `any`, `missing` and `match` in `WriteCondition`. `WriteCondition.match(token, require_writable=True)` also checks write access. Return changed paths, an optional token and atomicity in `BackendMutationReceipt`. | Verify exclusive creation and stale writes preserve existing files. Check both paths after a move. |
| Snapshots | Write pages first, then exclusively create `head.bin`. Check the old token and atomically replace the head on later publications. Confirm pages are obsolete before cleanup. | Test consecutive publications, competing writers, restart recovery and rebuilds after a missing page. |

[BaseStorage](../../../reme/plugins/file_system/components/storage/base.py) infers available operations from your methods. Declare `exclusive_create`, `atomic_replace` and `condition_check` separately in [StorageOperations](../../../reme/plugins/file_system/schema/storage.py). Local uses `optimistic` checks and SQLite transactions use `atomic`. Use `none` for unsupported checks.

For conditional writes, return a token for the bytes you committed. If the backend cannot supply a reliable token from metadata, use [WriteContent](../../../reme/plugins/file_system/components/storage/base.py) to compute a content token while consuming the input. Reopening a path after publication may read a later writer’s data.

Once these checks pass, consider batching small reads. Preserve order and byte limits. Fall back to `read_bytes` when a batch cannot be served. See the [SQLite implementation](../../../reme/plugins/file_system/components/storage/sqlite.py) and [index refresh](../memory_search.md#refresh).
