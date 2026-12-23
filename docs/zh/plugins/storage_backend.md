# 接入存储后端

想把笔记放到 SQLite、SSH 或 SFTP 上？先看[切换内置存储](../file_system.md)。如果文件已经存在于另一套系统，可以实现一个 Storage 后端，让 Shell 和 Python 沿用相同的路径。

![工作区 URI 经权限校验后变成根目录相对路径。只读访问需要三个方法，发布索引快照还需要写入保证](../../figure/reme5/storage.svg)

先按[开发入门](./index.md#install)安装 ReMe，跳过 Auto Finance。下面分两段练习。第一段只改配置，第二段才写 Python，两个例子可以分开跑。

## 先分清三个名字 {#binding}

打开一份笔记时，先看文件系统选了哪个存储，再看这个存储用的是哪段代码。下面用内置 SQLite 说明选法。已经知道怎么选，可以[直接写插件](#readonly)。

把以下内容保存为 `notes.yaml`。

```yaml
extends: file_system
components:
  storage:
    notes: {backend: sqlite}
  file_system:
    default: {storage: notes}
```

从下往上读，`default` 是文件系统实例，`notes` 是它要找的存储实例，`sqlite` 是干活的代码。若把 `notes` 改名，声明和引用两处都要改。只切换配置不会把原来的笔记搬过去。

```bash
reme start config=notes.yaml workspace_dir=.reme-demo-sqlite
```

用新工作区在另一终端重放[写入示例](../quick_start.md#notes)。路径仍为 `remefs://project/mailer/mon.md`。完成后停止演示服务。

## 先让一份文件能被读到 {#readonly}

下面让一份固定的内存目录提供 `remefs://project/hello.md`。在已安装 ReMe 的独立 Python 3.11+ 环境中，到仓库外执行下面两行命令。

```bash
mkdir -p catalog-example/catalog_demo
cd catalog-example
```

现在把下面的代码放进 `catalog_demo/__init__.py`。假设公司文档库只提供一个目录、一份文件。我们先用固定内容代替网络请求，确认三件事。

| 用户想做什么 | 后端方法 | 应该返回什么 |
| --- | --- | --- |
| `stat remefs://project/hello.md` | `stat` | 文件类型、大小和版本 |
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

`stat` 返回请求路径的元数据，`iterdir` 只列直接子项，`read_bytes` 逐块产生字节。固定的 `v1` 只适合不可变样例。实际内容变化时版本也应变化。后端接收相对根目录的 `BackendPath`，必须阻止符号链接或对象键映射越出配置根目录。取消读取时要释放连接和游标。

## 注册并验证 {#verify}

在同一个包内创建 `catalog_demo/plugin.yaml`。插件只在启用它的应用中注册。

```yaml
backends:
  catalog_demo: catalog_demo:CatalogStorage
```

在包目录的上一级创建 `pyproject.toml`。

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

在 `pyproject.toml` 旁创建 `catalog.yaml`。这个插件仅演示读取，所以只开放 Shell、Python 和诊断命令，关闭需要写入快照的索引维护任务。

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

在该目录安装并启动。发布前再按[安装包检查](./testing.md#wheel)确认 `catalog_demo/plugin.yaml` 随包安装。

```bash
python -m pip install .
reme plugins validate catalog-demo
reme start config=catalog.yaml workspace_dir=.reme-demo-catalog
```

另一终端中，前两条应分别列出文件和输出 `Hello from storage`，第三条写入应失败。重新读取时内容保持不变。

```bash
reme shell cmd="ls remefs://project"
reme shell cmd="cat remefs://project/hello.md"
reme shell cmd="echo changed > remefs://project/hello.md"
reme python <<'PY'
print(reme.cat("remefs://project/hello.md").text.strip())
PY
```

第三条出现 `path is not authorized` 是预期结果。最后用 Python 仍然读到 `Hello from storage`，就说明两个入口用的是同一份内容。测试完在服务终端按 Ctrl+C。

**能列目录却读不了文件？** 先看 `stat` 有没有把文件认成目录，再看 `read_bytes` 有没有按顺序交出字节。要是读到了旧工作区里的内容，先确认终端连的是刚才启动的服务，再核对 `storage: notes`。

## 要允许修改，还差什么？ {#snapshots}

假设两个人都打开了第 1 版。甲先保存，文件变成第 2 版。乙还在改第 1 版，保存时就该收到冲突提示。仅仅去掉 `read_only` 解决不了这个问题。后端要能检查版本，并保证检查到写入之间不会被别人抢先改掉。

索引快照是为了让下次启动更快。可以把 `head.bin` 想成目录页，先写好各页数据，再更新目录。即使中途断电，也应该能用原始文件重建索引。参照[快照实现](../../../reme/components/index/snapshot.py)和[文件系统测试](../../../tests/unit/test_file_system.py)逐项验证。

| 目标 | 要实现的语义 | 验收 |
| --- | --- | --- |
| 可写工作区 | 初始化需要 `mkdir`。按需实现 `write_bytes`、`rename`、`unlink`、`rmdir`、`append_bytes`、`set_times` | 空目录启动、新建冲突、并发修改、取消后回读 |
| 条件写入 | 处理 `WriteCondition` 的 `any`、`missing`、`version`。返回 `BackendMutationReceipt`，报告变更路径、版本及原子性 | 旧版本写入失败，原内容不变。移动后两条路径都要刷新 |
| 快照 | 发布数据页后首次独占创建 `head.bin`，以后按版本原子替换。清理旧页还会按版本删除 | 先后两次发布、竞争写入、重启恢复、缺页重建 |

[BaseStorage](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)会根据你实现了哪些方法判断后端能做什么。用 [StorageOperations](https://github.com/agentscope-ai/ReMe/blob/main/reme/schema/storage.py) 声明后端能保证什么。比如 Local 可以检查版本，但检查完到写入前，别人仍可能改文件。SQLite 可以把这两步放进同一个事务。

先通过这些测试，再考虑小文件批读。保持读取顺序和字节上限，无法批读时回退到 `read_bytes`。参考 [SQLite 实现](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/sqlite.py)和[索引刷新](../memory_search.md#refresh)。
