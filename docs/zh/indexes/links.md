# 链接图索引

周二的测试记录写错了，哪些结论也要改？用 `traverse` 反查引用它的笔记。

![链接从 links.md 指向 tue.md。正向查询从引用方出发，反向查询从被引用的笔记出发](../../figure/reme5/links.svg)

## Python 如何维护反链

[链接图](../../../reme/plugins/file_system/components/index/graph/local.py)从[正文](../../../reme/plugins/file_system/documents/markdown.py)解析 Markdown 和 Wiki 链接，同时记录引用来源和目标。下面两条边都从引用方指向目标，`#Evidence` 是第一条边的锚点。

```text
review.md ──[[links#Evidence]]──▶ links.md ──[See Tuesday](tue.md)──▶ tue.md
```

[解析器](../../../reme/plugins/file_system/documents/resolver.py)以来源目录为基准。`[[tue]]` 优先找同目录文件。其他目录有多个同名候选时，使用明确的相对路径。

把 `links.md` 的引用改指 `mon.md` 后，刷新会移除 `tue.md` 的这条反链，再为 `mon.md` 登记来源。只改文件头可复用原来的链接。

## 从两端查询同一条链接

在[练习目录](../quick_start.md#notes)创建两篇笔记。`Add File` 拒绝覆盖同名文件。如果第二篇创建失败，请检查 `changed_paths`，只补上缺少的文件。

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

等[刷新](../memory_search.md#refresh)后从两端查询。

```bash
reme traverse path=remefs://project/mailer/links.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

两次都能看到同一条边。反查时箭头方向也保持不变。

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
```

## 怎么选方向和深度 {#traverse}

默认 `direction=both`、`depth=1`。下表只列本次新增的链路。做过[快速开始](../quick_start.md#summary)或[搜索练习](../memory_search.md#links)时，`tue.md` 的入链还可能包括 `SUMMARY.md` 和 `decision.md`。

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

可以用 `review.md` 核对深度。把 `depth` 从 2 改回 1，它应从结果消失。若保留了[项目摘要](../quick_start.md#summary)，`SUMMARY.md` 直接引用了 `tue.md`，两次都在第 1 层。

`Edges` 保留原文的引用方向，`depth` 表示第一次遇到这条链接时的层数。`anchor=Evidence` 来自原文的 `#Evidence`。继续查目标笔记时只传文件路径，锚点留在链接里。

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
remefs://project/mailer/review.md -> remefs://project/mailer/links.md (depth=2, anchor=Evidence)
```

遍历使用广度优先搜索，先处理离起点近的笔记。节点按路径去重，边按来源、目标和锚点去重。即使两篇笔记互相引用，遍历也不会在它们之间反复循环。

## 从多篇笔记一起查 {#multiple}

查询多个起点时，给 `path` 传一个路径数组。通过 ReMe 的 Agent 工具调用时，如果模型把数组写成 JSON 字符串，工具会解析一次，再逐个检查路径和权限。直接调用 API 时，多路径仍须传数组。

```bash
reme traverse 'path=["remefs://project/mailer/review.md","remefs://project/mailer/tue.md"]' direction=both depth=1 --json
```

两篇起点都在第 0 层，`links.md` 在第 1 层只出现一次。结果包含任一起点能到达的笔记。要查共同引用，按 `metadata.graph.edges` 中的 `source` 和 `target` 比较。`seeds` 和 `nodes` 分别列出起点和全部节点。

## 没找到预期的链接时

- **只有起点**。检查 `depth`、`direction` 和原文。图片、外部网址、代码块中的链接都不会建立笔记之间的边。只有关键词时先用 [`search`](../memory_search.md) 找到文件路径。
- **节点显示 `indexed=false`**。链接图里暂时没有这份文件的索引记录。文件仍可能存在。先读目标路径，刚改过链接时等[索引刷新](../memory_search.md#refresh)再查。
- **起点超出范围**。[遍历步骤](../../../reme/plugins/file_system/steps/traverse.py)要求所有起点都在可读的索引范围内。任一起点越界，整次请求都会被拒绝。遍历途中只显示范围内的关联路径。
- **结果过大**。一次遍历最多保留 1,000 个节点和 4,000 条边。若 `metadata.graph.truncated` 为真，减少起点或深度，选中感兴趣的节点继续查。
