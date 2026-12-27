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
    notes:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: notes
```

文件系统实例 `default` 引用存储实例 `notes`，后者使用 `sqlite` 实现。重命名 `notes` 时同步修改引用。切换配置不会搬迁旧数据。

```bash
reme start config=notes.yaml workspace.root=.reme-demo-sqlite
```

用新工作区在另一终端重放[写入示例](../quick_start.md#notes)。路径仍为 `remefs://project/mailer/mon.md`。完成后停止演示服务。

## 先让一份文件能被读到 {#readonly}

在仓库外创建示例目录，提供一份只读的 `remefs://project/hello.md`。

```bash
mkdir -p catalog-example/catalog_demo/components
cd catalog-example
touch catalog_demo/__init__.py catalog_demo/components/__init__.py
```

把以下三个方法放进 `catalog_demo/components/catalog.py`。

| 用户想做什么 | 后端方法 | 应该返回什么 |
| --- | --- | --- |
| `stat -c '%F %s' remefs://project/hello.md` | `stat` | 类型和字节数 |
| `ls remefs://project` | `iterdir` | 只列出这个目录下一层的 `hello.md` |
| `cat remefs://project/hello.md` | `read_bytes` | 按顺序读出文件内容 |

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

`FileStat[BackendPath]` 使用相对于存储根目录的路径。时间用整数纳秒，未知属性留为 `None`。只有能可靠识别变化时才提供 `change_token`，否则调用方会读取内容。读取期间检测到文件被替换时报告 `file_conflict`。限制符号链接和对象键映射的范围，取消时释放连接和游标。

在 `iterdir` 中处理外部存储的名称时，可使用 `reme.plugins.file_system.schema.storage` 的 `listed_child(parent, name)`。如果返回 `UnsupportedEntry`，用 `yield` 交出该项后继续枚举。这样索引扫描可以跳过单个名称，普通目录访问仍会报告路径错误。读取目录本身的错误应向上报告。

## 注册并验证 {#verify}

在包内创建 `catalog_demo/plugin.yaml`。实现类只注册到启用插件的应用。

```yaml
requires:
  - file-system
backends:
  - components.catalog
```

在 `catalog-example/` 下创建 `pyproject.toml`。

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

在旁边保存 `catalog.yaml`。这里启用只读存储并停用索引维护。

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

安装并启动。发布前[检查 wheel](./testing.md#wheel) 是否包含 `catalog_demo/plugin.yaml`。

```bash
pip install .
reme config check config=catalog.yaml
reme start config=catalog.yaml workspace.root=.reme-demo-catalog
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

两人读取同一个文件，第一人先保存。第二人使用旧内容的标识提交受保护的写入时，应收到冲突。只有把检查和提交放在同一个不可分割的操作中，才可声明原子条件写。

索引快照是为了让下次启动更快。可以把 `head.bin` 想成目录页，先写好各页数据，再更新目录。即使中途断电，也应该能用原始文件重建索引。参照[快照实现](../../../reme/plugins/file_system/components/index/snapshot.py)和[文件系统测试](../../../tests/unit/test_file_system.py)逐项验证。

| 目标 | 要实现的语义 | 验收 |
| --- | --- | --- |
| 可写工作区 | 初始化需要 `mkdir`。按需实现 `write_bytes`、`rename`、`unlink`、`rmdir`、`append_bytes`、`set_times` | 空目录启动、新建冲突、并发修改、取消后回读 |
| 条件写入 | `WriteCondition` 有 `any`、`missing` 和 `match` 三种模式。`WriteCondition.match(token, require_writable=True)` 还要求已有文件可写。`BackendMutationReceipt` 记录变更路径、可选标识和原子性。 | 验证独占创建和过期写入不会覆盖原文，移动后核对两端。 |
| 快照 | 先写数据页，再独占创建 `head.bin`。后续发布要核对旧标识并原子替换。清理前确认页面已废弃。 | 测试连续发布、并发竞争、重启和缺页重建。 |

[BaseStorage](../../../reme/plugins/file_system/components/storage/base.py)根据已实现的方法推断可用操作。用 [StorageOperations](../../../reme/plugins/file_system/schema/storage.py) 分别声明 `exclusive_create`、`atomic_replace` 和 `condition_check`。Local 的条件检查为 `optimistic`，SQLite 事务为 `atomic`，不支持时用 `none`。

支持条件写入的后端应在写入回执中返回对应本次提交内容的标识。若元信息无法提供可靠标识，可用 [WriteContent](../../../reme/plugins/file_system/components/storage/base.py) 在消费输入时计算内容标识。发布后再打开路径，可能读到其他写入者的新内容。

先通过这些测试，再考虑小文件批读。保持读取顺序和字节上限，无法批读时回退到 `read_bytes`。参考 [SQLite 实现](../../../reme/plugins/file_system/components/storage/sqlite.py)和[索引刷新](../memory_search.md#refresh)。
