# 关键词与标签搜索

用 `reme search` 搜索已索引的笔记。MCP 工具名为 `reme_search`，HTTP 路径为 `/search`。默认检索范围是 `remefs://daily` 和 `remefs://digest` 中有权读取的文件。

| 想找什么 | CLI 示例 | 返回内容 |
| --- | --- | --- |
| 提到 SQLite 的段落 | `reme search query=SQLite` | 按相关性排列的原文片段 |
| 标记为 research 的笔记 | `reme search 'tags=["research"]' page=1` | 按路径排序的文件和标签 |
| 研究笔记中的 SQLite 段落 | `reme search query=SQLite 'tags=["research"]'` | 先按标签筛选，再按关键词排序 |

## 选择参数

至少给出一个非空关键词或标签。只传标签时只查标签索引。传入关键词时，内置配置通过 `components.keyword_index.default.backend` 选择 BM25。要按精确文本或正则表达式查找未索引的文件，可用 `reme shell cmd="rg -n SQLite remefs://project"`。

| 参数 | 用法 |
| --- | --- |
| `query` | 关键词。默认对 Markdown 正文评分，原文行号包含开头的元数据和空行 |
| `tags`、`tag_match` | 标签数组，默认 `any` 匹配任一标签，`all` 要求全部匹配 |
| `path` | 缩小范围，例如 `remefs://daily` |
| `limit` | 默认返回 5 个文件。只查标签时每页最多 1000 个文件 |
| `context_lines` | 仅限关键词搜索，默认保留命中行前后各 2 行，设为 0 只返回命中行 |
| `page` | 仅限标签查询，从 1 开始 |

## 读懂结果

关键词搜索的 `answer` 包含来源和原文片段，`metadata.results` 保存结构化结果。以下示例中，查询 `SQLite rollback` 命中第 6、7 行。`context_lines=1` 让相邻片段合并成第 5 至 8 行。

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

可用 `reme read path=remefs://daily/release.md start_line=5 end_line=8` 核对原文。超过展示预算时，`truncated` 为真。只查标签时，`answer.items` 列出当前页的文件和标签，`total_files` 和 `total_pages` 给出总数。

## 更新与重建

默认配置有两个内部 Cron Job。每个 Job 都按 BM25、标签、文件图谱的顺序执行三个 Step。Local 和 SQLite 共用这套调度。

- `refresh_indexes` 每 30 秒处理通过 ReMe 写入的变更。遇到正在核对的索引时，保留队列，下一轮再处理。
- `reconcile_indexes` 在服务启动后通过 `run_on_start: true` 后台核对来源版本，每天按应用时区在 03:00 通过 `steps` 重复核对。直接修改磁盘文件的变更可能要等到核对时才会被发现。核对会直接发布修复结果。

在 `default.yaml` 的 `jobs` 中调整各任务的 `cron`。关闭 `reconcile_indexes` 会同时关闭启动核对和每日核对。用 `reme health_check show_metadata=true` 查看索引状态。

索引根据文件变化异步更新。索引正在重建时，`metadata.error.code` 为 `index_rebuilding`。可稍后重试或先用 Shell 查询原文。

用 `reme list_tags` 浏览标签，或用 `reme traverse` 查看文件链接。关系摘要在 `answer` 中，节点和边在 `metadata.graph` 中。
