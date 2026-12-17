# 关键词与标签搜索

用 `reme search` 搜索已索引的笔记。MCP 工具名为 `reme_search`，HTTP 路径为 `/search`。`file_system` 预设检索有权读取的日记和摘要。`default` 和 Studio 还包括会话交接、全局记忆和项目记录。BM25 直接从工作区文件建索引，`source_dirs` 至少要指定一个来源目录。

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

可用 `reme shell cmd="sed -n '5,8p' remefs://daily/release.md"` 核对原文。超过展示预算时，`truncated` 为真。只查标签时，`answer.items` 列出当前页的文件和标签，`total_files` 和 `total_pages` 给出总数。

## 更新与重建

Local、SQLite、SSH 和 SFTP 使用同一套调度。两个内部任务依次更新 BM25、标签和文件图谱。`default` 和 Studio 还会更新供 `list_context` 使用的概览索引。

- 通过 ReMe 写文件时，`refresh_indexes` 收到 `index.changes` 通知，合并 0.25 秒内的修改后刷新。每 30 秒还会检查积压队列。
- `reconcile_indexes` 在服务启动时后台扫描一次，之后按应用时区每天凌晨 3 点扫描，核对新增、修改和删除的文件。直接用编辑器或远程工具修改文件后，通常要等到下一次扫描。
- 在 `default.yaml` 里用 `jobs.refresh_indexes.coalesce_seconds` 调整合并时间，用两个任务各自的 `cron` 调整检查周期。关闭 `reconcile_indexes` 会同时关闭启动核对和定时核对。
- 两个索引 Job 默认不对外开放。需要手动核对外部修改时，可在启动服务时设置 `jobs.reconcile_indexes.enable_serve=true`，然后执行 `reme reconcile_indexes`。

同一轮任务中，来源和权限相同的索引共享目录清单。仅修改 YAML 时会复用正文分词结果和链接，并更新命中行号。`name` 或 `description` 类型错误时，其余有效字段仍可用。单个文件解析失败会记录路径，下次核对时重试。联合搜索只返回正文与标签版本一致的结果。

每个索引在自己的目录中写入 `head.bin` 和 `parts/`。解析规则变化时，受影响的索引从源文件重建。用 `reme health_check show_metadata=true` 查看索引状态。

索引根据文件变化异步更新。索引正在重建时，`metadata.error.code` 为 `index_rebuilding`。可稍后重试或先用 Shell 查询原文。

用 `reme list_tags` 浏览标签，或用 `reme traverse` 查看文件链接。关系摘要在 `answer` 中，节点和边在 `metadata.graph` 中。
