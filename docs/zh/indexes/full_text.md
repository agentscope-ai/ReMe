# 全文索引

服务器在客户端超时前就收到了邮件吗？在[快速开始](../quick_start.md#notes)的两篇笔记里搜索 `accepted`，可以直接找到周二的原话。

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=0
```

使用原始示例笔记，等[索引刷新](../memory_search.md#refresh)后，预期输出如下。

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

## Rust 怎么排出第一名

建索引时，[全文索引组件](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/bm25.py)把 Markdown 正文交给 Rust。倒排表记录每个词出现在哪些文件、出现多少次、分布在哪些行。查询时可以从词找到候选文件，节省逐篇扫描的工作。

1. **限定范围**。[检索 Step](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/search.py)按路径和读取权限限定候选。带[标签](./tags.md)时还要先检查标签和版本。
2. **比较证据**。搜索多个词时，[Rust 的 `RemeIndex`](https://github.com/agentscope-ai/ReMe/blob/main/rust/src/fulltext/search.rs)先在每份文件里找出查询词覆盖最好的窗口，默认窗口为 8 行。同一个词只计一次，少见词权重更高。先按最佳窗口的加权覆盖度排名，覆盖度相同再比较整份文件的 BM25 分数。BM25 考虑词频、词的稀有程度和文档长度。
3. **保留前几名**。Rust 用有界堆保留所需的高分候选，省去对全部命中文档排序的开销。Python 核对源文件版本，跳过过期结果并安排刷新，必要时扩大候选范围。

## 为什么还要读原文件

`limit` 控制返回的文件数。`context_lines` 决定[回读片段](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/lines.py)时保留多少行上下文。将它改为 `1`，还能看到紧接着的待办。

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=1
```

`context_lines` 只控制回读范围，不改变排序窗口。多处命中的上下文相邻或重叠时会合并，因此 `[起始行-结束行]` 表示展示范围。要区分命中行和上下文，在 CLI 命令后加 `cli_json=true`，查看 `metadata.results` 中每个文件的 `passages[].matched_lines`。`truncated=true` 表示该文件有命中行或片段被截断。

给笔记加上 YAML 文件头后，第一行正文会后移。索引保存正文起始位置，用它把命中行换回文件中的实际行号。如果刚刚修改过文件，可用 [Shell](../shell.md) 直接核实最新内容。
