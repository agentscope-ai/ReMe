# Memory Search

Memory Search 是 ReMe 的记忆检索入口。默认后台持续把 `daily/`、`digest/` 里的 Markdown 构建成可搜索的 chunk 索引和
wikilink 图谱；查询时先召回最相关的片段，再沿着片段所在文件的双向链接展开上下文。`reme reindex` 以权威的内存态
`file_chunks` 为输入重建派生的 BM25 和 Embedding 索引；它不会重新扫描工作区、重新分块或改写 wikilink 图谱。

<p align="center">
  <img src="../figure/auto-index-and-memory-search.svg" alt="ReMe Auto Index and Memory Search 索引、召回、融合与链接展开流程" width="92%">
</p>

文件分层、frontmatter、wikilink 和 chunking 的通用语义见 [Memory as File](./memory_as_file.md)。这里重点说明索引维护和查询执行。

```text
workspace files
  ├─ index_update_loop: 发现 added / modified / deleted
  ├─ update_index_step: 文件 -> FileNode + FileChunk[]
  ├─ file_store: 保存 chunk、BM25、可选 embedding、wikilink graph
  └─ search_step: BM25 / vector 召回 -> RRF 融合 -> link expansion
```

## 它搜索什么

默认配置里的 `index_update_loop` 监听两类记忆目录：

- `daily_dir`：Auto Memory 生成的每日工作记忆和 session 记忆卡片。
- `digest_dir`：长期沉淀后的 digest 节点。

默认实时后缀只有 `md`。`resource_dir` 由独立的 `resource_watch_loop` 监听，并经 Auto Resource 转换成 daily 卡片后进入实时索引。
手动 `reindex` 只处理这些摄取路径已经接受的 chunk，因此不会扩大搜索文件范围。

## 索引怎么构建

### 索引更新

索引由后台 Job `index_update_loop` 维护，配置来自 `reme/config/default.yaml`：

```yaml
index_update_loop:
  backend: background
  watch_dirs: [daily_dir, digest_dir]
  watch_suffixes: [md]
  steps:
    - backend: init_changes_step
      monitor_type: file_store
      monitor_name: default
      dispatch_steps: [ update_index_step ]
    - backend: watch_changes_step
      dispatch_steps: [ update_index_step ]
```

启动时先跑 `init_changes_step`。它扫描 watch 目录，把磁盘上的文件 mtime 和 `file_store` 里已有的 `FileNode.st_mtime`
对比，算出新增、修改、删除三类变化，然后把 `context["changes"]` 交给 `update_index_step`。

服务运行期间由 `watch_changes_step` 接手。它用 `watchfiles.awatch()` 监听同一批目录，按 quiet window 聚合文件事件，再用
`coalesce_changes()` 把同一路径上的重复事件压成一批稳定变化。

Step 的 `watch_mode` 默认为 `awatch`。在需要切换的 `watch_changes_step` 上设置 `watch_mode: watch`，
即可在专用线程中运行 `watchfiles.watch()`。同一进程内嵌入多个 ReMe 应用时，这能避免长期监听占用 AnyIO
处理同步请求的共享线程额度。每个活跃 watcher 仍需要一个线程。两种模式共用过滤、批次处理及 `force_polling`
设置；Job 停止时也会停止并回收其专用监听线程。

`update_index_step` 真正写索引：

1. 按后缀选择 file chunker。
2. 把文件解析成一个 `FileNode` 和多个 `FileChunk`。
3. 对新增或修改的文件，先删除旧 chunk，再 upsert 新 chunk。
4. 对删除的文件，从 `file_store`、`keyword_index` 和 `file_graph` 清掉对应记录。
5. 有变化时 dump 到 `metadata/`，让下次启动可以恢复。

Markdown chunker 会解析 YAML frontmatter、标题结构和 wikilink，产出 `FileNode`、`FileChunk` 和 `FileLink`。更细的分块规则见
[Memory as File](./memory_as_file.md#memory-chunking)。

### 索引优化

BM25 和 FAISS HNSW 向量索引在删除节点时都采用墓碑（tombstone）标记而非物理移除，积累过多会拖慢搜索。为此内置了闲暇时间索引优化机制——
`optimize_index_cron` 定时任务在低峰期压缩墓碑并重建索引：

```yaml
optimize_index_cron:
  backend: cron
  cron: "0 2 * * *"
  steps:
    - backend: optimize_index_step
```

默认每天凌晨 2 点执行，调整 cron 表达式即可自定义调度时间。

## file_store 里有什么

默认 `file_store.default` 是 `local`：

```yaml
file_store:
  default:
    backend: local
    embedding_store: ""
    keyword_index: default
    file_graph: default
```

它组合三类能力：

| 部件                    | 默认状态 | 作用                                              |
|-------------------------|----------|---------------------------------------------------|
| `file_chunks`           | 启用     | 保存 `FileChunk` 文本、行号、分数、可选 embedding |
| `keyword_index.default` | 启用     | BM25 倒排索引，chunk id 是 doc id                 |
| `file_graph.default`    | 启用     | 保存 `FileNode` 和 wikilink 边                    |
| `embedding_store`       | 默认关闭 | 开启后为 chunk 生成 embedding，并支持向量召回     |

所以开箱搜索主要是 BM25 + 链接展开。把 `embedding_store: default` 打开后，`SearchStep` 会同时跑向量召回和关键词召回。

Embedding store 可通过 `health_check_timeout` 配置启动探测。临时失败只会跳过本次向量回填，BM25 仍可使用；
后续真实请求成功后会自动恢复缺失向量的回填。

已经完成真实服务验证的嵌入式集成可以调用 `resume_embedding(verified=True)`，修复同一向量空间内缺失的向量。
切换 Embedding 向量空间必须显式运行 `reindex` Job，并传入 `scope: embedding`；该 Job 成功完成前向量搜索保持不可用。
`scope: bm25` 只重建关键词索引；`scope: tag` 从当前文件图重建可选的标签索引；`scope: all` 依次重建
BM25、Embedding 和标签索引。BM25 和 Embedding 使用当前的 `file_chunks` 快照，标签索引使用文件图中
`FileNode` 的 frontmatter。

## 向量索引后端

启用 Embedding 后，`file_store.default.backend` 可选择 `local`、`zvec` 或 `faiss`。`local` 线性扫描向量；
`zvec` 使用进程内 HNSW 索引，并原生更新、删除向量；`faiss` 使用 FAISS HNSW 索引。后两者都保存可重建的
向量索引，记忆文件和 ReMe 的 chunk 数据仍是事实来源。

要使用 Zvec 或 FAISS，在[基础配置](./configuration.md#embedding-配置)中先配置 `as_embedding` 和
`embedding_store`，再将 `file_store.default.embedding_store` 设为 `default`，并把
`file_store.default.backend` 设为 `zvec` 或 `faiss`。`core` 安装包含相应依赖；默认配置仍使用 `local`，且不启用 Embedding。

## 怎么搜索

`search` Job 也是在 `default.yaml` 中配置：

```yaml
search:
  backend: base
  description: "Hybrid workspace search (vector + BM25, RRF-fused)."
  parameters:
    query: string
    limit: integer
    min_score: number
    start_date: string
    end_date: string
  steps:
    - backend: search_step
      vector_weight: 0.7
      candidate_multiplier: 5.0
      expand_links: true
      max_links_per_direction: 10
```

先在一个终端启动服务，并保持运行：

```bash
reme start config=default
```

在另一个终端调用已启动的服务：

```bash
reme search query="最近关于索引的讨论" limit=5
```

`start_date` 和 `end_date` 可以按 `YYYY-MM-DD` 做包含边界的日期过滤：

```bash
reme search query="索引回归" start_date=2026-06-01 end_date=2026-06-20 limit=10
```

`search_step` 的执行顺序是：

```mermaid
flowchart LR
    A["query + limit"] --> B["candidates = min(200, limit * candidate_multiplier)"]
    B --> C["file_store.vector_search(...)"]
    B --> D["file_store.keyword_search(...)"]
    C --> E["RRF 融合"]
    D --> E
    E --> F["min_score 过滤"]
    F --> G["截断到 limit"]
    G --> H["expand_links(...)"]
    H --> I["Response.answer + metadata"]
```

如果只有 BM25 有结果，就直接返回 BM25 排名；如果只有向量有结果，就直接返回向量排名；两边都有结果时，用 RRF 融合。RRF 不直接比较
BM25 分数和 cosine 分数，而是比较两个列表里的名次：

```text
fused_score = vector_weight / (60 + vector_rank)
            + keyword_weight / (60 + keyword_rank)
```

默认 `vector_weight=0.7`，所以启用 embedding 后语义召回权重更高；关键词仍能把精确词命中的 chunk 拉上来。

### 分数阈值

常规混合搜索建议保持 `min_score=0`（默认值），用 `limit` 选取排名靠前的结果。
正数 `min_score` 会在截断之前过滤返回分数，其尺度取决于本次查询实际有命中的分支：

| 有命中的分支 | 与 `min_score` 比较的分数 |
| --- | --- |
| 只有向量 | 向量后端的原始分数，范围取决于后端 |
| 只有 BM25 | BM25 原始分数，没有固定上限 |
| 两边都有 | 加权 RRF 排名分数，最大为 `1/61`（约 `0.01639`） |

RRF 分数表示排名贡献，不是归一化相关性或概率。最大值要求同一 chunk 在两个列表中都排第一；默认权重下，
仅来自向量分支的贡献最大为 `0.7/61`。调整 `vector_weight` 会改变各分支的贡献，但两个权重之和仍为 1。
当某个分支没有命中时，分数尺度会随查询切换，因此同一个正数阈值无法在所有模式下进行等价比较。
例如，`min_score=0.05` 会过滤掉所有混合结果，即使它们的原始向量或 BM25 分数很高。
当两边都有命中且阈值超过 `1/61` 时，搜索会记录警告。阈值仍会照常应用，不会因警告而降低或恢复已过滤结果。

## BM25 怎么工作

`keyword_search()` 调用 `keyword_index.retrieve(query, limit)`。BM25 索引里每个 chunk 是一篇文档：

- `doc_id` 是 `FileChunk.id`。
- `content` 是 `FileChunk.text`。
- tokenizer 把文本切成 token。
- 倒排表记录 token 出现在哪些 chunk 里、每个 chunk 的词频是多少。
- 查询时只对 query token 命中的 posting list 打分，再返回分数最高的 chunk id。

当文件被修改时，`LocalFileStore.upsert()` 会先删除该文件旧 `chunk_ids` 对应的 BM25 doc，再添加新 chunk 文本。删除采用 lazy
delete，后续可通过 optimize 压缩索引。

## 渐进式展开怎么看

Memory Search 的“渐进式”不是一次把全库内容塞进结果，而是分三层展开：

1. 第一层是 chunk 召回：只返回最相关的 `limit` 个文本片段。
2. 第二层是文件定位：每个结果带 `path:start_line-end_line`。调用 `read` 时需要把它们分别作为 `path`、
   `start_line` 和 `end_line` 传入，行号范围不是 `path` 的一部分。
3. 第三层是链接邻居：对命中文件调用 `expand_links()`，展开最多 `max_links_per_direction` 个 outlinks 和 inlinks。

展开的数据来自 `file_graph`，不是重新扫文件：

```text
命中 chunk
  -> chunk.path
  -> file_store.get_outlinks(path)
  -> file_store.get_inlinks(path)
  -> file_store.get_nodes(neighbor_paths)
  -> 渲染邻居的 path、name、description、anchor
```

这让搜索结果既保持短，又能看到“这条记忆连接到哪些长期节点、资源或其他 daily note”。如果某条结果值得继续追，可以用
`read path=...` 打开原文，或用 `traverse path=... depth=2` 沿 wikilink 图谱继续扩展。

## 返回结果长什么样

`SearchStep` 会把结果写到两个地方：

- `response.answer`：给人看的文本，每个命中块包含路径、行号、分数和 chunk 内容，后面跟 outlinks / inlinks。
- `response.metadata`：给程序看的结构化结果，包括 `results`、`link_expansion`、`counts`。

默认 `search` Job 没有结果可返回时，`response.answer` 保持 `""`，`success` 保持 `true`。
此时 `results` 为空列表，`counts.returned` 为 `0`，可选字段 `response.metadata.empty_result` 说明原因：

| `reason`       | 含义                                                            |
|----------------|-----------------------------------------------------------------|
| `no_results`   | 没有匹配结果，或所有候选都被 `min_score` 过滤。                    |
| `all_returned` | 符合分数要求的内容在同一 `tool_context_id` 中都已返回过。          |

该字段还包含便于阅读的 `message`。程序调用方应通过 `reason` 区分两种情况。
正常命中不包含 `empty_result`，正文格式保持原样。

通过 CLI 客户端调用已启动的服务时，可以开启已有的元数据显示选项查看原因：

```bash
reme search query="最近关于索引的讨论" show_metadata=true
```

典型文本结构：

```text
========== daily/2026-06-20/retrieval-regression.md:12-28 [score=0.0317 keyword=4.8120] ==========
...命中的记忆片段...
  outlinks (2):
    -> digest/indexing.md  name="Indexing"  description="..."
  inlinks (1):
    <- daily/2026-06-19.md  name="..."
```

`counts` 会告诉你本次向量、关键词各召回了多少候选，以及最终返回多少条。默认 embedding 关闭时，`vector` 通常是 `0`，`hybrid` 是
`false`。

## Traverse 返回格式

`TraverseStep` 会在 `response.answer` 中返回易读的已到达节点和有向边摘要。节点行会显示可用的 frontmatter 名称和简短描述；未索引路径会标明尚无索引 frontmatter，并说明文件仍可能存在于磁盘。当请求的深度和方向内没有到达的边时，答案会明确说明。

完整结构化 `TraverseGraph` 保存在 `response.metadata.graph`。这会将 `response.answer` 从图字典改为字符串。原先解析旧答案的程序调用方应迁移到 `response.metadata.graph`，读取 seeds、方向、深度、节点和边。

## 项目中的检索

项目 Markdown 和 daily、digest 一起进入工作区索引。绑定项目的 runtime 调用 `search_workspace` 时，服务在排序前将范围限定为当前项目目录；普通工作区搜索仍可查询所有已索引文档。Todo、Done、Idea 使用 `manage_notebook` 按项目、状态、关键词和分页精确查询，`get` 返回完整进展。项目目录直接从源文件发现，没有记录的空项目也会出现在 `list_projects` 中。
