# ReMe Engine

[English](README.md) | [简体中文](README_ZH.md)

ReMe 的内存计算引擎，提供 BM25 全文检索和流式文件计算。一个 Rust crate `reme-engine`，同时构建为独立的 Python 包 `reme-engine`，导入名为 `reme_engine`。

Rust 和 Python 都提供以下独立入口。

| 对象 | 职责 |
| --- | --- |
| `RemeIndex` | 原生分词、文档倒排索引、BM25 排序、索引内存字节的导入与导出。 |
| `RemeEngine` | 管理文件计算的共享预算和生命周期，通过 `RemeStream` 增量执行 21 种操作。 |
| `RemeFileWatcher` | 轮询文件元数据，识别新增、修改、替换和删除。 |
| `RemeJsonlWatcher` | 增量读取完整的 JSONL 记录，按处理成功的字节范围确认进度。 |
| `parse_patch`、`apply_patch` | 解析补丁交给自有存储后端，或直接应用到本地工作区。 |
| `view_image_bytes` | 将调用方提供的图片字节转换为预览。 |

索引、流式计算和图片预览处理调用方提供的文本或字节。监控器和 `apply_patch` 直接访问调用方授权的目录。

## 安装

### 开发 ReMe 应用

在仓库根目录安装应用及开发依赖。[应用的依赖清单](../pyproject.toml)锁定了已发布的 `reme-engine` 版本。支持的平台由 pip 安装预编译 wheel，无需编译本目录。

```bash
python -m pip install -e ".[core,dev]"
```

### 单独使用引擎

在独立环境里只安装引擎，然后检查该版本支持的操作和功能。

```bash
python -m pip install --only-binary=:all: reme-engine
```

```python
import reme_engine

info = reme_engine.engine_info()
assert info.package_version == reme_engine.__version__
print(info.supported_operations, info.supported_features)
```

[Maturin 配置](pyproject.toml)启用 crate 的可选 `python` 功能。`abi3-py311` wheel 支持标准 CPython 3.11+，覆盖 Linux（glibc）、macOS 和 Windows 的 x86_64 与 ARM64 架构。当前构建范围不含 PyPy、自由线程 CPython 或 musl。

修改 [Rust 源码](src/lib.rs)或 [Python 绑定](src/bindings/mod.rs)后，需要重新构建 wheel。按[开发和发布](#开发和发布)的步骤在隔离环境中验证同一份源码生成的 wheel。

## 在 Python 中轮询

两个监控器都能独立创建，不需要先创建 `RemeEngine`。每次 `poll()` 同步扫描一次，释放 GIL。调用方安排轮询间隔，也可以在另一个线程调用 `cancel()` 中断当前扫描。监控器不订阅系统事件，不启动后台线程，不向来源目录写文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from reme_engine import RemeFileWatcher, RemeJsonlWatcher

with TemporaryDirectory() as directory:
    root = Path(directory)
    with RemeFileWatcher(root, suffixes=["md"]) as files:
        assert not files.poll().errors
        (root / "note.md").write_text("Hello", encoding="utf-8")
        delta = files.poll()
        assert not delta.errors
        change, = delta.changes
        assert (change.kind, change.path) == ("added", Path("note.md"))

    with RemeJsonlWatcher(root, suffixes=["jsonl"]) as sessions:
        sessions.baseline()
        (root / "chat.jsonl").write_bytes(b'{"id":1}\n')
        batch = sessions.poll()
        assert not batch.errors
        chunk, = batch.chunks
        assert chunk.data == b'{"id":1}\n'
        saved = sessions.candidate(batch)
        sessions.ack(batch)

    with RemeJsonlWatcher(root, suffixes=["jsonl"]) as resumed:
        resumed.restore(saved)
        assert not resumed.poll().chunks
```

- 根目录必须存在。返回的路径是相对根目录的 `pathlib.Path`。`pattern` 用 `/` 分层，单个 `*` 只匹配一层内的字符。可以组合 `recursive`、`suffixes` 和 `filenames` 过滤文件。
- `RemeFileWatcher` 首次全扫只建立快照。之后用 `poll(files=[...])` 检查活跃文件，`poll(subtrees=[...])` 发现目录下的新文件，定期用 `poll()` 全扫。检查每次结果的 `errors`，区分读取失败和文件删除。
- `RemeJsonlWatcher.root` 返回监听目录，类型为 `pathlib.Path`。`restore_files(files_json)` 从 JSON 字节恢复各文件的游标。`restore(checkpoint)` 还会恢复扫描位置。`previous_record(path, cursor=None)` 读取指定游标或上次确认位置之前的一条记录。
- `RemeJsonlWatcher` 默认从头读。每个 `chunk.data` 是以换行结束的原始字节，可能为空。看到 `chunk.reset` 后先重置该文件的解析状态。调用方负责 JSON 解码。默认每轮最多读取 256 个文件、32 MiB 新数据，单行含换行最多 20 MiB。可用 `limits` 中的 `max_files`、`max_scan_bytes`、`max_record_bytes` 调整。检查 `batch.errors`，有积压时 `batch.has_more` 为真。
- 需要持久进度时，保存首次基线的 `sessions.checkpoint()`（JSON 字节）。用 `offsets = {chunk.path: end}` 指定已处理的完整行末尾。先将 `sessions.candidate(batch, offsets)` 返回的候选进度与解析状态一起持久保存，再调用 `sessions.ack(batch, offsets)` 确认。两处省略偏移量表示处理整批。只需追加单文件进度时，可用 `chunk.cursor_at(end)`。再次轮询会使上一批失效，未确认的内容会重试。重启时用 `sessions.restore(saved_checkpoint)` 恢复已提交的进度。

## 在 Rust 中轮询

直接在已授权的根目录创建监控对象。每次调用在当前线程中执行一次，调度和进度持久化由调用方负责。无需订阅操作系统文件事件。

```rust
use reme_engine::{RemeFileWatcher, RemeJsonlWatcher, watcher::WatchOptions};

let mut files = RemeFileWatcher::new("notes", WatchOptions::default())?;
let baseline = files.poll()?; // 继续前先检查 baseline.errors
let changes = files.poll()?.changes;

let rules = WatchOptions { pattern: Some("*/*/*/rollout-*.jsonl".into()), ..Default::default() };
let mut sessions = RemeJsonlWatcher::new("sessions", rules, Default::default())?;
sessions.baseline(|| false)?; // 仅首次启用时跳过历史
let batch = sessions.poll()?;
// 所有返回记录处理成功并持久保存候选游标后，再确认本批进度
sessions.ack(&batch, &batch.end_offsets())?;
```

- 调用 `poll_scope` 时可选择 `ScanScope::Files` 检查活跃文件，或用 `Subtrees` 扫描指定目录。周期性执行 `Full` 检查其他路径，并检查各路径的错误。两次扫描之间创建又删除的文件，以及所有被跟踪元数据都不变的原地改写，可能无法发现。
- JSONL 默认从头读，也可以调用 `baseline` 跳过历史，或用 `restore` 恢复进度。每个数据块的 `records()` 返回字节区间和以换行结束的原始字节。遇到截断、替换或重写时，根据 `reset()` 重置解析状态。调用方负责 JSON 解码。
- 用 `candidate(&batch, &offsets)` 生成待持久保存的完整进度，也可以用 `cursor_at(end)` 逐文件记录进度。重启时恢复已提交的 `JsonlCheckpoint`，先执行一次完整扫描。

## 工作区补丁与图片预览

```python
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

from reme_engine import apply_patch, parse_patch, view_image_bytes

patch = "*** Begin Patch\n*** Add File: note.md\n+Hello\n*** End Patch"
edit, = parse_patch(patch)
assert edit.kind == "add"
with TemporaryDirectory() as workspace:
    apply_patch(workspace, patch)
    note = Path(workspace, edit.path)
    assert note.read_text(encoding="utf-8") == edit.render("")

gif = b64decode("R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==")
preview = view_image_bytes(gif, detail="high")
assert (preview.width, preview.height) == (1, 1)
assert preview.image_url.startswith("data:image/png;base64,")
```

[`parse_patch(patch)`](src/tools/patch/mod.rs) 按顺序返回 `PatchEdit` 列表，解析时不写文件。每项包含 `path`、`kind` 和可选的移动目标 `destination`。对 `add` 和 `update` 调用 `render(original)` 得到新文本。`delete` 没有可生成的文本。自定义存储后端写入前应检查每个源路径和目标路径的权限。

`apply_patch` 支持新增、修改、移动和删除 UTF-8 文件，路径均相对于传入的工作区。移动通过修改块中的 `*** Move to:` 指定。修改支持多个按顺序匹配的 `@@` 块和 `*** End of File`。补丁和单个文本文件上限均为 8 MiB。各项修改依次执行，失败时报告出错路径和已完成的修改。更新保留文件权限和未修改行的换行符，成功后每项返回一行 A/M/D 摘要。

[`view_image_bytes(data, detail="high")`](src/tools/image.rs) 接收 PNG、JPEG、GIF 和 WebP 字节，按图片方向生成第一帧预览。输入上限为 32 MiB、3200 万像素。`high` 最长边为 2048 像素，最多容纳 2500 个 32 像素见方的小块。`original` 的对应上限为 6000 像素和 10000 块。静态 PNG、JPEG 和 WebP 经过解码校验，尺寸合适且无须旋转时直接返回原图字节。缩放保留原格式，GIF 取第一帧输出 PNG。文件访问和授权由调用方负责；ReMe 通过带权限限制的 FileSystem 后端读取图片。

`preview.width` 和 `preview.height` 表示返回图片的尺寸。`preview.image_url` 是可直接使用的 data URL。

## 全文检索

```python
from reme_engine import RemeIndex

with RemeIndex(tokenizer="jieba", encoding="utf-8") as index:
    index.upsert("notes/a.md", "南京市长江大桥\nRust BM25 search")
    index.upsert("notes/b.md", b"Python storage\nRust indexing")
    hit = index.search("BM25", limit=5)[0]
    assert (hit.document, hit.lines) == ("notes/a.md", (2,))
    data = index.export_bytes()

with RemeIndex(tokenizer="jieba", encoding="utf-8") as restored:
    restored.import_bytes(data)
    assert restored.stats().documents == 2
    assert restored.delete("notes/b.md")
```

| 方法 | 行为 |
| --- | --- |
| `upsert(document, content)` | 新增或整篇替换文档，接受 `bytes` / `str`。没有有效词时移除旧记录；校验失败保留旧记录。 |
| `delete(document) -> bool` | 删除文档及其倒排记录，不存在返回 `False`。 |
| `key in index`、`document_ids()` | 判断键是否存在，或列出已索引的文档键。 |
| `is_indexable(text)` | 检查当前分词配置能否从文本中提取有效词。 |
| `search(query, limit=5, *, allowed_documents=None, window_lines=None, min_score=0.0)` | 返回只读命中项组成的元组。每项包含 `document`、`score`、`coverage`、`lines` 和 `lines_truncated`。 |
| `export_bytes() -> bytes` | 将内存索引及其分析配置编码为字节。 |
| `import_bytes(data)` | 校验后整体替换内存索引，导入实例的配置必须一致；失败保留旧索引。 |
| `empty_like()` | 创建共享配置和分词器的暂存索引。 |
| `export_documents(keys)` | 导出选定文件的倒排记录和配置指纹。 |
| `prepare_update(removed, snapshots)`、`apply_update(update)` | 先按全库容量校验本批增删，再一次性提交到准备这批更新的索引。 |
| `window_lines=8`、`min_score=0.0` | 先按 BM25 分数过滤。指定窗口后，多词查询依次按最强窗口内不同词的 IDF 总和、整篇 BM25 分数和文档键排序。优先保留该窗口内不同词的代表行。 |
| `stats()` | 只读的文档数、不同词数、有效词次总数和计费状态字节数。 |
| `close()` / 上下文管理器 | 释放实例，重复关闭安全；已经返回的结果仍然可用。 |

`document` 是调用者提供的不透明标识，通常使用 workspace 相对逻辑路径，长度为 1–4128 个 UTF-8 字节，不包含 NUL。Rust 内部自动分配数字文档 ID，保存共享词文本、词频、去重行号及文档长度；不保留源文本，也不要求 Python 维护数字 ID 映射。

Python 绑定的 `allowed_documents`、`export_documents(keys)` 和 `prepare_update(removed, snapshots)` 接受文档键列表或元组。每个键都要满足单个文档键的要求。Rust 和 Python 先校验整批输入，再忽略未知键、合并重复键。键的数量不得超过 `max_documents`，UTF-8 总字节数不得超过 `max_index_bytes`。任何一项不合法，原索引都保持不变。

停用词最多 32,768 项，每项最多 4096 字节，合计最多 1 MiB。规范化之后也要满足这两项字节限制。

### 分词和评分

构造参数只能用关键字传入，实例创建后固定：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `tokenizer` | `"regex"` | Unicode 词法扫描；`"jieba"` 用 `jieba-rs` 和 HMM 处理连续汉字。 |
| `encoding` | `"utf-8"` | 严格解码 `bytes`，支持 `encoding_rs` 的编码标签；已解码的 `str` 直接使用。 |
| `lowercase` | `True` | 文档、查询和停用词使用相同的 Unicode 小写归一化。 |
| `split_identifiers` | `True` | 同时索引完整标识符，以及 camelCase、snake_case、点号分隔的子词。 |
| `stopwords` | `None` | 可选 list / tuple；最多 32768 项，每项最多 4096 字节，归一化前后合计均不超过 1 MiB。 |
| `k1`、`b` | `1.2`、`0.75` | BM25 词频饱和与长度归一化；要求有限的 `k1 > 0`、`0 <= b <= 1`。 |
| `index_limits` | `None` | 下文列出的严格限制字典。 |

`BaseFileSystem` 既能完整查询，也能通过 `base / file / system` 查询。`C++`、`C#`、`R` 会保留。regex 模式对汉字逐字处理，Jieba 模式按词处理。分词时，未发生归一化变化的重复词可以借用输入切片，减少每次出现都新建字符串的开销。

完整文档是一个 BM25 评分单位。文档长度和词频按最终有效词计算，包含标识符子词；同一词在一行出现三次，词频是 3，行号只记一次。查询词会去重。IDF 使用 `ln(1 + (N - df + 0.5) / (df + 0.5))`。

多词查询按任一词命中召回，只遍历匹配词的倒排记录累计分数，用有界堆取 Top K；同分按文档标识排序。默认 BM25 排序返回去重后按原文位置排列的行号；设置 `window_lines` 时优先返回局部证据强的行号，从 1 开始，按 LF 换行计数。它不是短语匹配，也不保证所有查询词在同一行。Python 根据行号读取原文，生成上下文片段。

`allowed_documents=None` 搜索全库，空序列不搜索任何文档。Python 可以先按路径、tags 或链接筛选，再交给 Rust 排名；筛选标识的数量受 `max_documents` 限制，字节总量受 `max_index_bytes` 限制；过滤不改变全库 IDF 和平均文档长度，访问授权仍由 Python 负责。`RemeIndex` 本身不提供 chunking、embedding、向量检索、RRF、文件监控或对外的文档版本参数。

### Python 负责加载和保存

调用方决定索引字节保存在何处。下面以字典模拟存储，替换一份文档并确认另一份仍然可查。

```python
from reme_engine import RemeIndex

with RemeIndex() as index:
    index.upsert("a", "first draft")
    index.upsert("b", "unchanged")
    storage = {"fulltext.index": index.export_bytes()}

with RemeIndex() as live, live.empty_like() as staging:
    live.import_bytes(storage["fulltext.index"])
    staging.upsert("a", "final version")
    part = staging.export_documents(("a",))
    update = live.prepare_update(removed=(), snapshots=(part,))
    assert update.document_ids() == ["a"]
    live.apply_update(update)
    assert live.search("final")[0].document == "a"
    assert "b" in live and not live.search("draft")
```

`RemeIndexUpdate.document_ids()` 列出即将写入的文档键，请在提交前读取。同一份更新只能交给准备它的索引使用一次。提交失败后，应重新准备更新再重试。

不需要 Python `json.dumps()` 或整个索引的 dict/list 转换，也不向 Rust 传物理路径、文件句柄和存储回调。二进制缓存内部包含格式标识和校验和，导出顺序不依赖临时数字文档 ID。缓存缺失、配置不一致或损坏时，由 Python 从源文档重建。源文件变更、索引更新、tags、Markdown links 之间的协调也由 Python 负责。

## 流式文件计算

```python
from reme_engine import RemeEngine

limits, _ = RemeEngine.resolve_limits()
chunk_size = limits["input_chunk_bytes"]
with RemeEngine(limits) as engine:
    with engine.open("digest", {"algorithm": "md5"}) as stream:
        output = bytearray()

        def collect(batch):
            while True:
                output.extend(batch.output)
                if not batch.busy:
                    return batch
                batch = stream.drain()

        batch = collect(stream.drain())
        source = b"abc"
        offset = 0
        while offset < len(source) and not batch.done:
            batch = stream.feed(source[offset:offset + chunk_size])
            offset += batch.consumed
            batch = collect(batch)
        batch = collect(stream.finish())
        assert batch.status == 0
        assert output == b"900150983cd24fb0d6963f7d28e17f72"
```

`engine.open(operation, configuration=None, operation_limits=None)` 创建计算流。`engine.validate(...)` 校验配置并编译内嵌程序，不执行程序。配置字典拒绝未知字段；字段与默认值见 [config.rs](src/api/config.rs) 和 [limits.rs](src/api/limits.rs)。

| 操作 | 配置重点 |
| --- | --- |
| `search` | `pattern`、`fixed`、`ignore_case`、前后文、反选、`only_matching`、计数/静默/文件选择、`max_count`；输出匹配、上下文和文件事件，文件事件包含 `matched_parts` 计数。 |
| `line_select`、`head`、`tail` | 包含端点的行范围、行数或字节数、`from_start` 正数行偏移。 |
| `wc`、`cut`、`uniq`、`tr`、`nl` | LF / ASCII 单词 / 字节计数、字段或 Unicode 码点范围（`characters=true`）、相邻分组、字节转换、行号。 |
| `sort` | 支持数值排序、按单位排序（`human_numeric=true`）、倒序、去重和字段键。按单位排序时依次比较符号、单位和精确十进制数。 |
| `diff` | 两个标签和上下文，受限 UTF-8 unified diff。 |
| `digest` | `algorithm="md5"` 或 `"sha256"`。 |
| `paste`、`comm` | 多输入、分隔符、串行模式或隐藏列；`comm` 要求输入有序。 |
| `base64`、`hex` | 编解码、换行、分组、长度和偏移。 |
| `format`、`sequence` | 格式串与参数；任意精度整数起点、步长、终点和分隔符。 |
| `sed`、`jq`、`awk` | 下文说明的受限内嵌语言。 |

`RemeEngine.resolve_limits(engine_limits, operation_limits)` 校验覆盖值，返回引擎和算子实际使用的数值配置。单算子的状态上限留空时沿用引擎限制。分块时使用返回的 `input_chunk_bytes`。

每个 `RemeBatch` 包含 `consumed`、`output`、`events`、`status`、`busy`、`done`、`stop_scope`。每次最多供给 `input_chunk_bytes` 字节（默认 64 KiB），按实际 `consumed` 推进；`busy=True` 时先继续 `drain`，再供给输入。事件与字节输出分开处理。字节输出遵守 `output_chunk_bytes`；不可拆分的事件超过这个目标时，单独占用一个批次。事件按原生内容与结构开销计费，不乘 JSON 转义膨胀系数，仍受状态和输出总量限制；搜索行继续受 `max_record_bytes` 限制。最终状态只在 `finish` 且排空剩余工作后出现；search 无匹配、diff 有差异时返回状态 1。

| 输入形式 | 驱动顺序 |
| --- | --- |
| 单输入 | 初始 `drain` → `feed/drain` → `finish/drain`。 |
| search/sed/awk/jq 的逻辑文件 | 初始 `drain`；每个文件 `begin_file(label)` → `drain` → `feed/drain` → `end_file/drain`；最后 `finish/drain`。标签不提供文件访问权限。 |
| diff/paste/comm | 初始 `drain`，用 `wants()` 决定 `feed_input/end_input` 的输入号，每步排空，最后 `finish/drain`。 |
| format/sequence/jq null input | 排空生成工作，再 `finish/drain`，不供给字节。 |

对于 `paste`、`comm` 和 `diff`，如果手上已有多个输入缓冲区，可以调用 `consumed, batch = stream.feed_inputs(chunks)`。传入元组，每个输入对应一段 `bytes`，每段最多 `input_chunk_bytes` 字节。Rust 按 `wants()` 的顺序取数据；调用方按 `consumed` 中各自的字节数推进输入，并在 `batch.busy` 时继续 drain。遇到所需输入的空缓冲区会暂停取数。该输入确实结束时，等 `wants()` 请求它再调用 `end_input(i)`。调用返回时即释放对传入缓冲区的借用。

`done=True` 表示停止请求：`stop_scope="input"` 停当前文件，`"operation"` 停整个操作。仍需排空并关闭逻辑文件边界，再收尾。`cancel()` 释放原生状态和计算流名额，后续工作报 `CANCELLED`，不执行 awk `END`；关闭操作可以重复调用。

内嵌语言只实现固定子集：

- `sed` 支持数字、正则和末行（`$`）地址、范围、分组、`=`、`p/d/q`、替换、捕获引用和全局替换。行号跨文件连续计算。
- `jq`：`slurp` 将多个逻辑文件的输入值汇为数组，受 JSON 和状态预算限制，支持 `."key"` 引号字段访问。JSON 访问、迭代、管道、构造、算术、条件、变量和固定内置函数；不支持导入、环境访问和输入回调。
- `awk`：BEGIN/END、模式与动作、字段、变量/数组、控制流、next/exit、print/printf、固定内置函数；不支持外部进程、文件 I/O 和用户自定义函数。

在这些子集中，jq 的逗号输出先于管道结合，对象字段之间的逗号仍作为分隔符。`//` 逐个输出真值；宽对象逐个计算字段，字段数量不计为虚拟机栈深度。`%` 将两个操作数截断并饱和转换为有符号 64 位整数，转换后除数为零会报错。AWK 空记录有零个字段，正则分隔符忽略空匹配。空字段和不存在的字段是空字符串；未初始化的变量及数组元素还能按数字零比较。

jq 数字索引及 `has` 向零截断小数。JSON 对象按键排序保存和遍历。AWK `FS=""` 按 Unicode 字符拆分。正则分支采用 Rust 的首个匹配分支规则。

jq 算术和比较运算先计算右侧，再按右侧结果的顺序分别组合左侧结果；右侧没有结果时，不计算左侧。对象按字段声明顺序计算，某个字段没有结果就停止构造。

正则采用 Rust regex 语义，不支持环视和模式反向引用，替换支持捕获引用。这些是内存计算操作，不是 shell，也不提供完整的系统 sed/jq/awk 兼容。AWK 字符串只在语言解析时转义一次；独立的 `format` 操作还会处理 shell 风格的反斜杠转义。diff 统一按 LF 分行，单独的 CR 作为内容保留。

## 限制和并发

索引默认限制：

| 字段 | 默认值 |
| --- | --- |
| `max_documents` | 1,000,000 篇可检索文档 |
| `max_document_bytes` | 8 MiB，检查原始字节和解码后的 UTF-8 文本 |
| `max_tokens_per_document` | 1,000,000 个有效词次 |
| `max_token_bytes` | 4096 字节 |
| `max_index_bytes` | 256 MiB 保守计费状态 |
| `max_query_bytes` | 64 KiB |
| `max_results` | 1000 |
| `max_lines_per_hit` | 1000，纯 BM25 取最早行号，位置排名优先保留最强窗口内各查询词的证据，省略行时标记截断 |
| `max_snapshot_bytes` | 256 MiB |

替换文档时同时计费旧记录与新准备数据；导入时同时计费旧索引与待导入状态。因此接近上限时，即使最终数据能装下，也可能拒绝替换。空内容更新仍可删除旧记录。输入文本、进程内共享的 Jieba 词典、查询临时空间和 Python 结果不属于 `allocated_bytes`；它不是进程 RSS。

文件计算默认 16 个流、每流 16 MiB、共享 64 MiB 状态、64 KiB 输入/输出批次、每步 20000 工作额度。操作默认输出总量 8 MiB、记录 256 KiB、sort 4 MiB / 50000 条、diff 2 MiB / 20000 行、程序 32 KiB、VM 一百万步。完整契约见 [limits.rs](src/api/limits.rs)。常驻索引单独计费。

原生工作释放 GIL。同一个可变索引或流句柄由调用者串行调度；重叠调用立即报 `INVALID_STATE`。不同句柄可在不同工作线程上运行。同步方法仍需等待结果；asyncio 应用应使用自己管理的有界 worker，并协调同一句柄的调用顺序。模块不创建线程池，Rust 和 Python 共享进程的 CPU 资源；单个操作不会自动拆成多核算法。

资源限制和分步执行不能保证硬超时或限制进程总内存。有些库调用无法中途打断，取消协程也不会终止已在运行的原生线程。

- 引擎和索引错误提供 `RemeEngineError.code`、`message` 和 `details`。句柄关闭后仍可读取命中项和批次等结果。
- 轮询结果的 `errors` 可能包含单个路径的错误。监控参数无效时可能抛出 `ValueError`。文件操作、补丁和无效图片字节可能引发 `OSError`。不支持的图片 `detail` 会引发 `ValueError`。

每次流调用中，输入与待执行的 VM、排序工作共享一份工作额度。Rust 内部会连续处理多条记录，直到额度耗尽或达到输出批次目标，减少往返 Python 的次数，并保留部分消费、背压和停止边界。一个批次不一定对应一条记录。

## 开发和发布

开发独立引擎时，先安装[指定的 Rust 工具链](rust-toolchain.toml)和本机链接工具。从仓库根目录打开 POSIX 终端。[tests/native/main.rs](tests/native/main.rs) 是原生测试入口。

```bash
(
  set -e
  cd engine
  rustup component add rustfmt clippy
  cargo fmt --all -- --check
  cargo clippy --locked --all-targets --features python -- -D warnings
  cargo test --locked
)
```

在独立虚拟环境里构建并验证当前源码。先生成源码包，再使用全新的 Cargo 构建目录从源码包构建 wheel，避免复用旧的二进制文件。[Python 测试](tests/python/)验收这个刚安装的 wheel。即便版本号相同，应用环境里的已发布扩展也可能缺少当前改动。

```bash
(
  set -e
  work=$(mktemp -d)
  python -m venv "$work/venv"
  . "$work/venv/bin/activate"
  python -m pip install build 'pytest>=9.2'
  (cd engine && CARGO_TARGET_DIR="$work/target" python -m build --outdir "$work/dist")
  python -m pip install "$work"/dist/reme_engine-*.whl
  python -I -m pytest -c engine/pyproject.toml engine/tests/python -q
)
```

Rust 测试覆盖流协议、资源预算、BM25 评分与更新、监听器和内嵌程序。Python 测试检查安装后的包元数据、类型声明、原生调用与并发行为。提交改动前，在仓库开发环境中运行 `pre-commit run --all-files`。

参见[小文件读取与搜索评测](https://reme.agentscope.io/zh/research/performance)。

[引擎 CI](../.github/workflows/ci-rust.yml) 调用[共享构建流程](../.github/workflows/_build-engine.yml)验证 crate、源码包和各平台 wheel。[发布流程](../.github/workflows/release-engine.yml)核对 `engine-v<VERSION>` 标签与 [Cargo.toml](Cargo.toml) 中的版本。手动运行时可只构建或选择发布目标。发布需要 crates.io 令牌和 PyPI 可信发布者配置。引擎发布后，应用需要采用该版本时再更新[应用依赖](../pyproject.toml)。

## 源码入口

| 路径 | 职责 |
| --- | --- |
| [`src/lib.rs`](src/lib.rs) | Rust 公共模块和对外导出。 |
| [`src/api/`](src/api/) | 算子配置、限制、批次、错误与能力清单。 |
| [`src/runtime/`](src/runtime/) | 流生命周期、预算、输入记录与输出背压。 |
| [`src/ops/`](src/ops/) | 各算子、内嵌语言与[多输入处理](src/ops/merge/inputs.rs)。 |
| [AWK](src/ops/awk/vm/) 和 [jq](src/ops/jq/vm/) | AWK 将变量存储、内置函数和待输出记录分开。jq 将表达式求值和结果收集分开。暂停后都从上次进度继续。 |
| [`src/fulltext/`](src/fulltext/) | 分词、倒排表、BM25 和快照。 |
| [`src/watcher/`](src/watcher/) | 文件扫描、JSONL 记录与游标。 |
| [`src/tools/`](src/tools/) | 补丁解析、工作区编辑和图片预览。 |
| [`src/bindings/mod.rs`](src/bindings/mod.rs) | Python 导出入口。同目录的模块负责类型转换、句柄锁和 GIL 管理。 |
| [`src/bindings/watcher/`](src/bindings/watcher/) | `mod.rs` 共享元数据，`files.rs` 绑定文件轮询，`jsonl.rs` 绑定 JSONL 进度管理。 |
| [`reme_engine.pyi`](reme_engine.pyi) | Python 公共类型。Maturin 将其安装为 `reme_engine/__init__.pyi`，并带上 `py.typed`。 |
| [原生集成测试](tests/native/) | 从 `main.rs` 运行算子、协议、索引和监听器测试。 |
| [Python 绑定测试](tests/python/) | 使用与当前源码匹配的 wheel 验证公开接口、输入校验和句柄生命周期。 |

[Cargo.toml](Cargo.toml) 声明依赖，[Cargo.lock](Cargo.lock) 锁定版本。依赖许可证见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。
