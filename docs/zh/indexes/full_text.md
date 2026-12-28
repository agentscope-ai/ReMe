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

![Rust 对包含 accepted 的文件排名。Python 核对原文并读出周二的匹配行。](../../figure/reme5/full_text.svg)

## 从正文到倒排表

[文档读取器](../../../reme/plugins/file_system/components/index/source.py)拆出 YAML 文件头，记录正文偏移。只有正文送入 [Rust 分词器](../../../rust/src/fulltext/tokenizer.rs)。默认的 `regex` 模式逐字处理汉字，`jieba` 模式对连续汉字分词。分词器按配置处理大小写和停用词。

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

1. **筛选候选。** [查询步骤](../../../reme/plugins/file_system/steps/search.py)限定可读路径。有[标签条件](./tags.md)时，先核对标签和正文是否来自同一份原文。[全文索引](../../../reme/plugins/file_system/components/index/keyword/bm25.py)按词查找候选文件。
2. **比较命中。** [Rust](../../../rust/src/fulltext/search.rs) 默认按连续 8 行计算查询词覆盖度。每个词在窗口内只算一次，越少见权重越高。先比较每篇笔记最好的窗口，再用整篇的 BM25 分数打破平局。BM25 考虑词频、稀有程度和文档长度。
3. **核对原文。** Python 读取候选文件，用同一次读取的字节核对整份文件的摘要并提取片段。如果文件已被替换，即使新文件超过单文件上限（默认 8 MiB），搜索也会跳过旧命中，安排刷新并继续查找其他结果。权限不足或读取预算耗尽时，搜索仍会报错。

## 为什么还要读原文件

`limit` 控制返回的文件数。`context_lines` 决定[回读片段](../../../reme/plugins/file_system/components/index/keyword/lines.py)时保留多少行上下文。将它改为 `1`，还能看到紧接着的待办。

```bash
reme search query=accepted path=remefs://project/mailer limit=1 context_lines=1
```

`context_lines` 只控制回读范围，不改变排序窗口。多处命中的上下文相邻或重叠时会合并，因此 `[起始行-结束行]` 表示展示范围。要区分命中行和上下文，在 CLI 命令后加 `--json`，查看 `metadata.results` 中每个文件的 `passages[].matched_lines`。`truncated=true` 表示该文件有命中行或片段被截断。

给笔记加上 YAML 文件头后，第一行正文会后移。索引保存正文起始位置，用它把命中行换回文件中的实际行号。如果刚刚修改过文件，可用 [Shell](../shell.md) 直接核实最新内容。

接下来给两篇笔记[加上标签](./tags.md)，观察相同正文如何在不同的候选范围内参与排名。
