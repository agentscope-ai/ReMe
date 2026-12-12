# 记忆检索

每份有可检索正文的 Markdown 文件算一篇 BM25 文档。默认搜索绑定 FileSystem 的 `remefs://daily` 和 `remefs://digest`。每份结果包含源 URI、版本以及一个或多个命中片段。原文从第 1 行开始，frontmatter 和空行保留原行号，只有正文参与评分。

## 搜索

在一个终端启动服务。

```bash
reme start config=default
```

在另一个终端查询。

```bash
reme search query="SQLite" limit=5 context_lines=2
reme search query="SQLite" context_lines=0
reme search query="发布" start_date=2026-06-01 end_date=2026-06-30
reme search query="SQLite" 'tags=["research"]'
```

| 参数 | 含义 |
| --- | --- |
| `query` | 必填，查询文本 |
| `limit` | 最多返回的文件数，默认 5 |
| `context_lines` | 命中上下各取几行，默认 2；填 0 只返回命中行 |
| `min_score` | 最低 BM25 分数，默认 0 |
| `start_date`、`end_date` | 带日期来源路径的起止日期，包含两端 |
| `tags` | 匹配任一指定标签。标签索引不可用时返回错误 |

在授权、日期、标签等过滤生效后，单词查询按全库 BM25 分数排名。多词查询先比较每份文件里最强的连续 8 行：将这段内出现的每个不同查询词的 IDF 相加，相同的词只计一次。覆盖分相同再比较整篇 BM25 分数，最后按 URI 排序。`min_score` 作用于整篇 BM25 分数。`context_lines` 只改变展示范围。排名窗口可以通过 `components.keyword_index.default.window_lines` 调整，改动无需重建快照。

## 读懂结果

查询 `SQLite rollback` 命中第 6、7 行时，`context_lines=1` 将两个范围合并成第 5～8 行。示例中的分数和版本令牌用于说明返回格式。

```json
{
  "path": "remefs://daily/release.md",
  "version": "source-v7",
  "score": 1.35,
  "coverage": 2.1,
  "passages": [
    {
      "start_line": 5,
      "end_line": 8,
      "matched_lines": [
        6,
        7
      ],
      "content": "准备\nSQLite 发布\nrollback 步骤\n验证\n"
    }
  ],
  "truncated": false
}
```

每份文件只读一次。相交或相邻的片段合并，间隔较远的命中单独展示。超过命中行数或正文字节预算时优先保留证据最强的位置，并置 `truncated=true`。已变化的文件重新排队。相同 `tool_context_id` 只扣除已展示过的同版本命中行，后续仍可找到同一文件里的新证据。可用 `reme reme_read path=remefs://daily/release.md start_line=5 end_line=8` 读取指定范围。

## 更新与重建

FileSystem 在写入、编辑、移动、删除成功后，将涉及的来源 URI 加入内存队列。默认 CronJob 每 5 秒消费一次。Local 还监听外部编辑。启动核对比较来源版本，找回停机期间的改动。

```bash
reme reindex scope=bm25
```

重建直接通过绑定的 FileSystem 读取来源。Local 和 SQLite 使用相同的逻辑快照路径。默认清单是 `remefs://indexes/bm25/default/v1.bin`，同级 `v1.part/` 存放以内容哈希命名的数据页。一次增量更新只改涉及的桶，再发布一份清单。来源型快照损坏时，查询返回 `index_rebuilding`，直到从原文恢复完成。

## Traverse 返回格式

`TraverseStep` 会在 `response.answer` 中返回易读的已到达节点和有向边摘要。节点行会显示可用的 frontmatter 名称和简短描述；未索引路径会标明尚无索引 frontmatter，并说明文件仍可能存在于磁盘。当请求的深度和方向内没有到达的边时，答案会明确说明。

完整结构化 `TraverseGraph` 保存在 `response.metadata.graph`。这会将 `response.answer` 从图字典改为字符串。原先解析旧答案的程序调用方应迁移到 `response.metadata.graph`，读取 seeds、方向、深度、节点和边。
