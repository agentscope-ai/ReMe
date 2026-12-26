# 接入存储后端

已有 [SQLite、SSH 或 SFTP](../file_system.md) 可直接改配置。其他文档库需要实现 Storage 后端，才能沿用同一套 Shell 和 Python 路径。

![工作区 URI 经权限校验后变成根目录相对路径。只读访问需要三个方法，发布索引快照还需要写入保证](../../figure/reme5/storage.svg)

准备好[开发环境](../developers.md#next)。可以先试 SQLite 配置，也可[直接实现只读插件](#readonly)。

## 先分清三个名字 {#binding}

将以下配置保存为 `notes.yaml`。

```yaml
extends: file_system
components:
  storage:
    notes: {backend: sqlite}
  file_system:
    default: {storage: notes}
```

文件系统实例 `default` 引用存储实例 `notes`，后者使用 `sqlite` 实现。重命名 `notes` 时同步修改引用。切换配置不会搬迁旧数据。

```bash
reme start config=notes.yaml workspace_dir=.reme-demo-sqlite
```

用新工作区在另一终端重放[写入示例](../quick_start.md#notes)。路径仍为 `remefs://project/mailer/mon.md`。完成后停止演示服务。

## 先让一份文件能被读到 {#readonly}

在仓库外创建示例目录，提供一份只读的 `remefs://project/hello.md`。

```bash
mkdir -p catalog-example/catalog_demo
cd catalog-example
```

把以下三个方法放进 `catalog_demo/__init__.py`。

| 用户想做什么 | 后端方法 | 应该返回什么 |
| --- | --- | --- |
| `stat --json remefs://project/hello.md` | `stat` | 文件类型、大小和版本 |
| `ls remefs://project` | `iterdir` | 只列出这个目录下一层的 `hello.md` |
| `cat remefs://project/hello.md` | `read_bytes` | 按顺序读出文件内容 |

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

固定版本 `v1` 只适合不可变数据。实际内容改变时也要更新版本。后端收到的 `BackendPath` 相对于存储根目录。限制符号链接和对象键映射的范围，取消读取时释放连接和游标。

在 `iterdir` 中处理外部存储的名称时，可使用 `reme.schema.storage` 的 `listed_child(parent, name)`。如果返回 `UnsupportedEntry`，用 `yield` 交出该项后继续枚举。这样索引扫描可以跳过单个名称，普通目录访问仍会报告路径错误。读取目录本身的错误应向上报告。

## 注册并验证 {#verify}

在包内创建 `catalog_demo/plugin.yaml`。实现类只注册到启用插件的应用。

```yaml
backends:
  catalog_demo: catalog_demo:CatalogStorage
```

在 `catalog-example/` 下创建 `pyproject.toml`。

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

在同目录创建 `catalog.yaml`。只读示例关闭需要写入快照的维护任务，开放 Shell、Python 和诊断命令。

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

安装并启动。发布前[检查 wheel](./testing.md#wheel) 是否包含 `catalog_demo/plugin.yaml`。

```bash
pip install .
reme plugins validate catalog-demo
reme start config=catalog.yaml workspace_dir=.reme-demo-catalog
```

终端二先确认能列出 `hello.md` 并读到 `Hello from storage`。

```bash
reme shell cmd="ls remefs://project"
reme shell cmd="cat remefs://project/hello.md"
```

这条写入应返回 `path is not authorized`。

```bash
reme shell cmd="echo changed > remefs://project/hello.md"
```

最后用 Python 确认内容没有变化，再到服务终端按 Ctrl+C。

```bash
reme python <<'PY'
print(reme.cat("remefs://project/hello.md").strip())
PY
```

能列目录却读不了文件时，检查 `stat` 的文件类型和 `read_bytes` 的输出顺序。读到其他内容时先核对服务地址和 `storage: notes`。

## 要允许修改，还差什么？ {#snapshots}

假设两个人都打开了第 1 版。甲先保存，文件变成第 2 版。乙还在改第 1 版，保存时就该收到冲突提示。仅仅去掉 `read_only` 解决不了这个问题。后端要能检查版本，并保证检查到写入之间不会被别人抢先改掉。

索引快照是为了让下次启动更快。可以把 `head.bin` 想成目录页，先写好各页数据，再更新目录。即使中途断电，也应该能用原始文件重建索引。参照[快照实现](../../../reme/components/index/snapshot.py)和[文件系统测试](../../../tests/unit/test_file_system.py)逐项验证。

| 目标 | 要实现的语义 | 验收 |
| --- | --- | --- |
| 可写工作区 | 初始化需要 `mkdir`。按需实现 `write_bytes`、`rename`、`unlink`、`rmdir`、`append_bytes`、`set_times` | 空目录启动、新建冲突、并发修改、取消后回读 |
| 条件写入 | 处理 `WriteCondition` 的 `any`、`missing` 和 `version` 三种模式。设置 `require_writable=True` 时，替换已有文件前还要确认文件可写。例如 `WriteCondition("version", token, require_writable=True)` 要同时检查版本和可写性。返回 `BackendMutationReceipt`，报告变更路径、版本及原子性 | 旧版本写入失败，原内容不变。移动后两条路径都要刷新 |
| 快照 | 发布数据页后首次独占创建 `head.bin`，以后按版本原子替换。清理旧页还会按版本删除 | 先后两次发布、竞争写入、重启恢复、缺页重建 |

[BaseStorage](../../../reme/components/storage/base.py)会根据你实现了哪些方法判断后端能做什么。用 [StorageOperations](../../../reme/schema/storage.py) 声明后端能保证什么。比如 Local 可以检查版本，但检查完到写入前，别人仍可能改文件。SQLite 可以把这两步放进同一个事务。

先通过这些测试，再考虑小文件批读。保持读取顺序和字节上限，无法批读时回退到 `read_bytes`。参考 [SQLite 实现](../../../reme/components/storage/sqlite.py)和[索引刷新](../memory_search.md#refresh)。
