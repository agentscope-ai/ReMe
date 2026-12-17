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

索引、流式计算和图片预览处理调用方提供的文本或字节。监控器和 `apply_patch` 直接访问调用方授权的目录。

## 在 Python 中轮询

两个监控器都能独立创建，不需要先创建 `RemeEngine`。每次 `poll()` 同步扫描一次，释放 GIL。调用方安排轮询间隔，也可以在另一个线程调用 `cancel()` 中断当前扫描。监控器不订阅系统事件，不启动后台线程，不向来源目录写文件。

```python
from reme_engine import RemeFileWatcher, RemeJsonlWatcher

with RemeFileWatcher("notes", suffixes=["md"]) as files:
    baseline = files.poll()
    for change in files.poll().changes:
        print(change.kind, change.path)

with RemeJsonlWatcher("sessions", pattern="*/*/*/rollout-*.jsonl") as sessions:
    sessions.baseline()  # 仅首次启用时跳过历史
    batch = sessions.poll()
    for chunk in batch.chunks:
        print(chunk.path, chunk.start, chunk.end, len(chunk.data))
    sessions.ack(batch)  # 示例将打印视为处理成功
```

- 根目录必须存在。返回的路径是相对根目录的 `pathlib.Path`。`pattern` 用 `/` 分层，单个 `*` 只匹配一层内的字符。可以组合 `recursive`、`suffixes` 和 `filenames` 过滤文件。
- `RemeFileWatcher` 首次全扫只建立快照。之后用 `poll(files=[...])` 检查活跃文件，`poll(subtrees=[...])` 发现目录下的新文件，定期用 `poll()` 全扫。检查每次结果的 `errors`，区分读取失败和文件删除。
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
from reme_engine import apply_patch, view_image_bytes

apply_patch(workspace, "*** Begin Patch\n*** Add File: notes/a.md\n+你好\n*** End Patch")
# image_bytes 由调用方通过已获授权的存储读取提供。
preview = view_image_bytes(image_bytes, detail="high")
# preview.image_url 可直接作为图片输入。width 和 height 是返回图片的尺寸。
```

`apply_patch` 支持新增、修改、移动和删除 UTF-8 文件，路径均相对于传入的工作区。移动通过修改块中的 `*** Move to:` 指定。修改支持多个按顺序匹配的 `@@` 块和 `*** End of File`。补丁和单个文本文件上限均为 8 MiB。各项修改依次执行，失败时报告出错路径和已完成的修改。更新保留文件权限和未修改行的换行符，成功后每项返回一行 A/M/D 摘要。

[`view_image_bytes(data, detail="high")`](src/tools/image.rs) 接收 PNG、JPEG、GIF 和 WebP 字节，按图片方向生成第一帧预览。输入上限为 32 MiB、3200 万像素。`high` 最长边为 2048 像素，最多容纳 2500 个 32 像素见方的小块。`original` 的对应上限为 6000 像素和 10000 块。静态 PNG、JPEG 和 WebP 经过解码校验，尺寸合适且无须旋转时直接返回原图字节。缩放保留原格式，GIF 取第一帧输出 PNG。文件访问和授权由调用方负责；ReMe 通过带权限限制的 FileSystem 后端读取图片。

已移除按路径读取的 `view_image(workspace, path, ...)` API。调用方应通过自己的存储后端读取已获授权的图片字节，再传给 `view_image_bytes(data, ...)`。

## 安装

支持标准 CPython 3.11+。安装匹配平台的预编译 wheel 时，不需要 Rust：

```bash
python -m pip install reme-engine
```

Maturin 从 `rust/Cargo.toml` 读取引擎版本。引擎发布到 PyPI 后，ReMe 需要使用新版时，再更新根目录 `pyproject.toml` 的 `reme-engine` 依赖。

从源码构建需要 Rust 1.100.1 和本机链接工具。在仓库根目录执行：

```bash
python -m pip install ./rust
```

`rust/pyproject.toml` 使用 Maturin，启用同一个 crate 的可选 `python` feature。`abi3-py311` 让每个平台的一个稳定 ABI wheel 支持标准 CPython 3.11 及更新版本。wheel 构建配置覆盖 Linux（glibc）、macOS 和 Windows 的 x86_64 和 ARM64 两种架构。未配置 PyPy、自由线程 Python 和 musl wheel。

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
| `search(query, limit=5, *, allowed_documents=None)` | 返回只读结果元组，包含 `document`、`score`、`coverage`、`lines`、`lines_truncated`。 |
| `export_bytes() -> bytes` | 将内存索引及其分析配置编码为字节。 |
| `import_bytes(data)` | 校验后整体替换内存索引，导入实例的配置必须一致；失败保留旧索引。 |
| `empty_like()` | 创建共享配置和分词器的暂存索引。 |
| `export_documents(keys)` | 导出选定文件的倒排记录和配置指纹。 |
| `prepare_update(removed, snapshots)`、`apply_update(update)` | 先按全库容量校验本批增删，再一次性提交到准备这批更新的索引。 |
| `search(query, limit, allowed_documents=[uri], window_lines=8, min_score=0)` | 先过滤文件和整篇 BM25 分数。多词查询按局部不同词的 IDF 总和、文件 BM25、文档键依次排序。命中行按局部证据强度排列，同强度优先保留最强窗口中不同词的代表行，最后按行号排序。 |
| `stats()` | 只读的文档数、不同词数、有效词次总数和计费状态字节数。 |
| `close()` / 上下文管理器 | 释放实例，重复关闭安全；已经返回的结果仍然可用。 |

`document` 是调用者提供的不透明标识，通常使用 workspace 相对逻辑路径，长度为 1–4128 个 UTF-8 字节，不包含 NUL。Rust 内部自动分配数字文档 ID，保存共享词文本、词频、去重行号及文档长度；不保留源文本，也不要求 Python 维护数字 ID 映射。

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

Rust 只进行内存转换。Python 自己的存储可以直接接收和提供字节：

```python
# read / write 属于调用方的存储实现。
storage.write("fulltext.index", index.export_bytes())
index.import_bytes(storage.read("fulltext.index"))
```

不需要 Python `json.dumps()` 或整个索引的 dict/list 转换，也不向 Rust 传物理路径、文件句柄和存储回调。二进制缓存内部包含格式标识和校验和，导出顺序不依赖临时数字文档 ID。缓存缺失、配置不一致或损坏时，由 Python 从源文档重建。源文件变更、索引更新、tags、Markdown links 之间的协调也由 Python 负责。

## 流式文件计算

```python
from reme_engine import RemeEngine

with RemeEngine() as engine:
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
            batch = stream.feed(source[offset:offset + 65536])
            offset += batch.consumed
            batch = collect(batch)
        batch = collect(stream.finish())
        assert batch.status == 0
        assert output == b"900150983cd24fb0d6963f7d28e17f72"
```

`engine.open(operation, configuration=None, operation_limits=None)` 创建计算流。`engine.validate(...)` 校验配置并编译内嵌程序，不执行程序。配置字典拒绝未知字段；字段与默认值见 [config.rs](src/api/config.rs) 和 [limits.rs](src/api/limits.rs)。

| 操作 | 配置重点 |
| --- | --- |
| `search` | `pattern`、`fixed`、`ignore_case`、前后文、反选、计数/静默/文件选择、`max_count`；输出匹配、上下文和文件事件。 |
| `line_select`、`head`、`tail` | 包含端点的行范围、行数或字节数、`from_start` 正数行偏移。 |
| `wc`、`cut`、`uniq`、`tr`、`nl` | LF / ASCII 单词 / 字节计数、字段或 Unicode 码点范围（`characters=true`）、相邻分组、字节转换、行号。 |
| `sort` | 支持数值排序、按单位排序（`human_numeric=true`）、倒序、去重和字段键。按单位排序时依次比较符号、单位和精确十进制数。 |
| `diff` | 两个标签和上下文，受限 UTF-8 unified diff。 |
| `digest` | `algorithm="md5"` 或 `"sha256"`。 |
| `paste`、`comm` | 多输入、分隔符、串行模式或隐藏列；`comm` 要求输入有序。 |
| `base64`、`hex` | 编解码、换行、分组、长度和偏移。 |
| `format`、`sequence` | 格式串与参数；任意精度整数起点、步长、终点和分隔符。 |
| `sed`、`jq`、`awk` | 下文说明的受限内嵌语言。 |

每个 `RemeBatch` 包含 `consumed`、`output`、`events`、`status`、`busy`、`done`、`stop_scope`。每次最多供给 64 KiB，按实际 `consumed` 推进；`busy=True` 时先继续 `drain`，再供给输入。事件与字节输出分开处理。字节输出遵守 `output_chunk_bytes`；不可拆分的事件超过这个目标时，单独占用一个批次。事件按原生内容与结构开销计费，不乘 JSON 转义膨胀系数，仍受状态和输出总量限制；搜索行继续受 `max_record_bytes` 限制。最终状态只在 `finish` 且排空剩余工作后出现；search 无匹配、diff 有差异时返回状态 1。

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
- `jq`：JSON 访问、迭代、管道、构造、算术、条件、变量和固定内置函数；不支持导入、环境访问和输入回调。
- `awk`：BEGIN/END、模式与动作、字段、变量/数组、控制流、next/exit、print/printf、固定内置函数；不支持外部进程、文件 I/O 和用户自定义函数。

在这些子集中，jq 的逗号输出先于管道结合，对象字段之间的逗号仍作为分隔符。`//` 逐个输出真值；宽对象逐个计算字段，字段数量不计为虚拟机栈深度。`%` 将两个操作数截断并饱和转换为有符号 64 位整数，转换后除数为零会报错。AWK 空记录有零个字段，正则分隔符忽略空匹配。空字段和不存在的字段是空字符串；未初始化的变量及数组元素还能按数字零比较。

jq 数字索引及 `has` 向零截断小数。JSON 对象按键排序保存和遍历。AWK `FS=""` 按 Unicode 字符拆分。正则分支采用 Rust 的首个匹配分支规则。

jq 算术和比较运算先计算右侧，再按右侧结果的顺序分别组合左侧结果；右侧没有结果时，不计算左侧。对象按字段声明顺序计算，某个字段没有结果就停止构造。

正则采用 Rust regex 语义，不支持环视和模式反向引用，替换支持捕获引用。这些是内存计算操作，不是 shell，也不提供完整的系统 sed/jq/awk 兼容。此前未生效的 `sed.extended` 参数现在会被拒绝，调用时应省略，所有模式统一使用 Rust regex 语法。AWK 字符串只在语言解析时转义一次；独立的 `format` 操作还会处理 shell 风格的反斜杠转义。diff 统一按 LF 分行，单独的 CR 作为内容保留。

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

资源限制和协作分步不是硬超时或 RSS 限制，部分库调用无法在中途打断，协程取消也不会终止已经运行的原生线程。异常使用 `RemeEngineError.code/message/details`；结果只读，句柄关闭后仍然有效。

每次流调用中，输入与待执行的 VM、排序工作共享一份工作额度。Rust 内部会连续处理多条记录，直到额度耗尽或达到输出批次目标，减少往返 Python 的次数，并保留部分消费、背压和停止边界。一个批次不一定对应一条记录。

## 开发和发布

在仓库根目录运行，工具链由 `rust/rust-toolchain.toml` 固定：

```bash
rustup component add --toolchain 1.100.1 rustfmt clippy
cargo +1.100.1 fmt --manifest-path rust/Cargo.toml --all -- --check
cargo +1.100.1 clippy --locked --manifest-path rust/Cargo.toml --all-targets --features python -- -D warnings
cargo +1.100.1 test --locked --manifest-path rust/Cargo.toml
pre-commit run --all-files

python -m pip install build pytest
python -m build rust --outdir rust/dist
python -m pip install --force-reinstall rust/dist/reme_engine-*.whl
python -I -m pytest -c rust/python_tests/pytest.ini rust/python_tests -q
```

构建先生成 sdist，再从 sdist 构建 wheel。Rust 测试覆盖操作行为、流生命周期、预算、独立 BM25 公式对照、分词、更新原子性和缓存校验。Python 测试调用实际安装的扩展，检查包信息、类型文件和线程调用。引擎 CI 检查 rustfmt 和 Clippy。运行 `cargo +1.100.1 fmt --manifest-path rust/Cargo.toml --all` 可以自动格式化代码。

基准覆盖全部 21 个操作。先安装 release wheel 和 [run.py](benchmarks/run.py) 中使用的命令行工具。macOS 优先使用系统自带的程序，包括 `openssl`、`seq`、`jq` 和 `xxd`。

```bash
python rust/benchmarks/run.py --output-dir /tmp/reme-engine-bench --repetitions 7 --chunks 512,4096,65536
cargo +1.100.1 run --release --locked --manifest-path rust/Cargo.toml --example benchmark -- /tmp/reme-engine-bench/cases.json 7 65536
```

Python 脚本生成固定输入和命令行参考结果，校验输出及退出状态，记录耗时中位数、哈希、输入输出大小和 API 调用次数。Rust 示例使用同一份参考结果，排除 Python 调用开销。原生引擎在计时前读取输入。Python 计时包括打开流、收集事件和生成可比较的输出。命令行计时包括进程启动和管道传输。`diff`、`paste` 和 `comm` 的命令行程序会在计时内读取两份准备好的文件。`format` 和 `sequence` 均从参数读取输入。仅将 VM 总步数上限提高到一亿，其他限制保持默认。结果取决于本机工具；macOS/BSD 数据不能代表 GNU/Linux 性能。生成的数据和结果应放在仓库外；省略 `--output-dir` 时使用临时目录。`--prepare` 只生成输入和参考结果。

`ci-rust.yml` 验证原生包。`_build-engine.yml` 为独立的 `release-engine.yml` 构建 crate、sdist 和各平台 wheel。`engine-v<VERSION>` 标签对应 Cargo 版本；手动运行可以选择发布目标，也可以只构建。发布需要仓库配置 crates.io token 和 PyPI trusted publisher。

| 路径 | 职责 |
| --- | --- |
| `src/api/` | 公共配置类型、限制、批次、异常和能力信息。 |
| `src/runtime/` | 流生命周期、共享预算、输入记录和输出背压。 |
| `src/ops/` | 固定操作实现，以及内嵌语言的解析器和 VM。 |
| `src/fulltext/` | 分词、文档与倒排表、BM25、内存缓存编解码。 |
| `src/bindings/` | Python 转换、共享句柄锁、GIL 边界和只读结果。 |
| `tests/`、`python_tests/` | Rust 测试与安装后的 Python 扩展测试。 |
| `reme_engine.pyi` | 由 Maturin 打包的 Python 公共类型声明。 |

引擎在 [Cargo.toml](Cargo.toml) 中声明依赖，构建时使用 Rust 1.100.1 和 [Cargo.lock](Cargo.lock) 锁定的版本。依赖许可证见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。
