# 链接图索引

如果周二的测试结果写错了，除了改原文，还要改哪些笔记？用 `traverse` 就能反过来查谁引用了它。也可以顺着一条结论里的链接，找到当初做决定的依据。

![链接从 links.md 指向 tue.md。正向查询从引用方出发，反向查询从被引用的笔记出发](../../figure/reme5/links.svg)

## Python 如何维护反链

[链接图](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/graph/local.py)从[正文](../../../reme/components/index/markdown.py)解析 Markdown 链接和 Wiki 链接。写入出链时，它还按目标路径保存来源。因此反查 `tue.md` 时可以直接读取来源列表。只修改文件头时，正文摘要值保持不变，已有链接可以复用。

使用 `[[tue]]` 这样的 Wiki 短链接时，优先解析同目录文件。如果本地没有且可读范围内存在多个同名候选，索引无法唯一确定目标。此时改用明确的相对路径。仅写出文件名或行号不会建立链接。

[链接解析器](../../../reme/components/index/resolver.py)依据来源文件的目录展开相对路径。下面的两条边都从引用方指向目标。`#Evidence` 是第一条边的锚点，目标节点仍是 `links.md`。

```text
review.md ──[[links#Evidence]]──▶ links.md ──[See Tuesday](tue.md)──▶ tue.md
```

如果把 `links.md` 的引用改为 `mon.md`，刷新时会先移除旧的反向关系，再把来源登记到 `mon.md`。从 `tue.md` 反查时，这条来源就会消失。删除引用方也会清理它贡献的边。

## 从两端查询同一条链接

在[快速开始](../quick_start.md#notes)的演示工作区中新建 `links.md` 和 `review.md`。先确认没有同名文件，以免覆盖。`review.md` 通过 Wiki 链接引用 `links.md` 的 Evidence 小节，`links.md` 再通过 Markdown 链接引用 `tue.md`。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/links.md
+# Evidence
+[See Tuesday](tue.md)
*** Add File: remefs://project/mailer/review.md
+[[links#Evidence]]
*** End Patch
PATCH
```

等待[索引刷新](../memory_search.md#refresh)，分别从引用方和被引用方查询。

```bash
reme traverse path=remefs://project/mailer/links.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

两次查询的起点不同，但结果中都会出现同一条边，箭头始终从写下链接的文件指向目标。

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
```

## 怎么选方向和深度 {#traverse}

从中间的 `links.md` 出发，只传 `path` 就能同时看到它引用的 `tue.md` 和引用它的 `review.md`。默认 `direction=both`、`depth=1`。

| 想了解什么 | 从哪篇笔记出发 | 参数 | 除起点外会看到 |
| --- | --- | --- | --- |
| 只看起点的索引信息 | `links.md` | `depth=0` | 无，结果只列出起点 |
| 这篇笔记引用了谁 | `links.md` | `direction=forward` | `tue.md` |
| 谁直接引用了周二的结论 | `tue.md` | `direction=backward` | `links.md` |
| 还有哪些笔记间接引用它 | `tue.md` | `direction=backward depth=2` | `links.md` 和 `review.md` |

要检查周二的结论影响了哪些笔记，可以反查两层。

```bash
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=2
```

`Nodes` 中的数字表示从起点最少走几条链接能到达这篇笔记。示例中，直接引用位于第 1 层，间接引用位于第 2 层。

```text
[0] remefs://project/mailer/tue.md
[1] remefs://project/mailer/links.md
[2] remefs://project/mailer/review.md
```

`Edges` 保留原文的引用方向，`depth` 表示第一次遇到这条链接时的层数。`anchor=Evidence` 来自原文的 `#Evidence`。继续查目标笔记时只传文件路径，锚点留在链接里。

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
remefs://project/mailer/review.md -> remefs://project/mailer/links.md (depth=2, anchor=Evidence)
```

遍历使用广度优先搜索，先处理离起点近的笔记。节点按路径去重，边按来源、目标和锚点去重。即使两篇笔记互相引用，遍历也不会在它们之间反复循环。

如果之前已经写过[项目摘要](../quick_start.md#summary)，`SUMMARY.md` 也引用了 `tue.md`。上面的示例只列出本次新增的引用链，实际反查会多出摘要这条来源。

## 从多篇笔记一起查 {#multiple}

把两端的笔记放进同一个 `path` 数组，看看它们分别和哪些笔记直接相连。

```bash
reme traverse 'path=["remefs://project/mailer/review.md","remefs://project/mailer/tue.md"]' direction=both depth=1 cli_json=true
```

两个起点都算第 0 层。从哪个起点走一步都能到 `links.md`，所以它在第 1 层，只列一次。

注意，只从其中一个起点能到达的笔记也会列出来。想知道两篇笔记共同引用了谁，就看每条链接从哪篇笔记出发（`source`），指向哪篇笔记（`target`）。

`cli_json=true` 在 CLI 中显示完整响应。`metadata.graph` 包含去重后的起点 `seeds`、节点 `nodes` 和链接 `edges`。同一对文件指向不同锚点时会保留多条边。要核对结论，复制返回的路径读取原文。节点里的名称和摘要来自文件头，文本结果只显示最多 200 个字符的摘要。

## 没找到预期的链接时

- **只有起点**。检查 `depth`、`direction` 和原文。图片、外部网址、代码块中的链接都不会建立笔记之间的边。只有关键词时先用 [`search`](../memory_search.md) 找到文件路径。
- **节点显示 `indexed=false`**。链接图里暂时没有这份文件的索引记录。文件仍可能存在。先读目标路径，刚改过链接时等[索引刷新](../memory_search.md#refresh)再查。
- **起点超出范围**。[遍历步骤](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/traverse.py)要求所有起点都在可读的索引范围内。任一起点越界，整次请求都会被拒绝。遍历途中只显示范围内的关联路径。
- **结果过大**。一次遍历最多保留 1,000 个节点和 4,000 条边。若 `metadata.graph.truncated` 为真，减少起点或深度，选中感兴趣的节点继续查。
