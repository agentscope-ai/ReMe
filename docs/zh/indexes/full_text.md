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

![搜索 accepted 后，Rust 选出排名靠前的文件，Python 核对版本并回读周二笔记的命中行](../../figure/reme5/full_text.svg)

## 从正文到倒排表

[文档读取器](../../../reme/components/index/source.py)拆出 YAML 文件头，记录正文偏移。只有正文送入 [Rust 分词器](../../../rust/src/fulltext/tokenizer.rs)。默认的 `regex` 模式逐字处理汉字，`jieba` 模式对连续汉字分词。分词器按配置处理大小写和停用词。

看两份原始笔记中的三个词。这里仅展示[倒排索引](../../../rust/src/fulltext/index.rs)里与问题有关的部分。

| 词 | 周一 mon.md | 周二 tue.md |
| --- | --- | --- |
| `mail` | 第 1 行 | 第 1 行 |
| `accepted` | 无 | 第 1 行 |
| `retry` | 无 | 第 3 行 |

只记得 `mail` 时，两篇都是候选。再加上 `accepted`，周二在同一行覆盖了两个查询词。可以用下面的命令比较，`tue.md` 应排在 `mon.md` 前面。

```bash
reme search 'query=mail accepted' path=remefs://project/mailer limit=2 context_lines=0
```

## Rust 怎么排出第一名
建索引时，[ReMe](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/bm25.py) 把 Markdown 正文交给 Rust，列出一张按词查文件的表，叫作“倒排表”。比如查 `accepted`，表里就记着哪些文件有这个词、各出现几次、分别在第几行。这样每次搜索就不用从头读完所有笔记。
建索引时，[全文索引组件](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/bm25.py)把 Markdown 正文交给 Rust。倒排表记录每个词出现在哪些文件、出现多少次、分布在哪些行。查询时可以从词找到候选文件，节省逐篇扫描的工作。

1. **先看你能查哪些文件。** [ReMe](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/search.py) 只在你指定的路径和有权读取的文件里找。如果还选了[标签](./tags.md)，先核对标签和文件版本。
2. **再看哪段话最符合你的问题。** 比如搜 `mail accepted`，两个词出现在相邻几行，比只反复出现 `mail` 更有用。[搜索引擎](https://github.com/agentscope-ai/ReMe/blob/main/rust/src/fulltext/search.rs)默认每次看连续 8 行，给每篇笔记找出得分最高的一段。同一个搜索词在这段里只算一次，越少见的词分量越大。段落得分相同时，再比较整篇笔记的 BM25 分数。这个分数会考虑词出现了几次、有多少篇笔记用过这个词，以及笔记有多长。
3. **最后核对原文还在不在。** Rust 边查边留下排名靠前的结果，省去给全部文件排序的时间。Python 再检查文件版本。碰到过期的记录，就先跳过，安排更新，必要时再多找几篇补上。

## 为什么还要读原文件

`limit` 控制返回的文件数。`context_lines` 决定[回读片段](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/keyword/lines.py)时保留多少行上下文。将它改为 `1`，还能看到紧接着的待办。

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=1
```

`context_lines` 只控制回读范围，不改变排序窗口。多处命中的上下文相邻或重叠时会合并，因此 `[起始行-结束行]` 表示展示范围。要区分命中行和上下文，在 CLI 命令后加 `cli_json=true`，查看 `metadata.results` 中每个文件的 `passages[].matched_lines`。`truncated=true` 表示该文件有命中行或片段被截断。

给笔记加上 YAML 文件头后，第一行正文会后移。索引保存正文起始位置，用它把命中行换回文件中的实际行号。如果刚刚修改过文件，可用 [Shell](../shell.md) 直接核实最新内容。

接下来给两篇笔记[加上标签](./tags.md)，观察相同正文如何在不同的候选范围内参与排名。
