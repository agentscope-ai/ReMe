# 标签索引

周一用 `timeout` 描述故障，周二写的是 `timed out`。给两篇笔记加上相同的 `mail` 标签，就能把它们一起找出来。

## 比较任一命中和全部命中

在[演示工作区](../quick_start.md#notes)运行。用 [`update_frontmatter`](../file_system.md#frontmatter) 写入标签时，`key` 填索引配置的字段名，默认是 `memory_tags`。`value` 传完整的字符串数组，先合并要保留的标签，传 `[]` 可清空。标签在索引时归一化，文件保留传入的值。

```bash
reme update_frontmatter path=remefs://project/mailer/mon.md key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mailer/tue.md key=memory_tags 'value=["mail","retry"]'
```

等[刷新](../memory_search.md#refresh)后运行下面三条命令。

```bash
reme list_tags path=remefs://project/mailer
reme search 'tags=["mail","retry"]' tag_match=any path=remefs://project/mailer
reme search 'tags=["mail","retry"]' tag_match=all path=remefs://project/mailer
```

| 查询 | 两份示例文件的结果 |
| --- | --- |
| `list_tags` | `mail` 有 2 份文件，`retry` 有 1 份 |
| `any`，默认值 | 取并集，返回 `mon.md` 和 `tue.md` |
| `all` | 取交集，只返回 `tue.md` |

使用 `tag_match=all` 时，只要有一个标签超过长度上限，或不含任何字母、汉字或数字，查询就会返回空结果。例如，查询 `["mail","💡"]` 时，`all` 找不到任何笔记，`any` 则会返回两篇笔记。加上关键词查询时也遵循这条规则。

## 用 list_tags 查看标签和文件数 {#list-tags}

想复用项目里常见的标签，先按文件数排序。下面只取第一名，方便看清每个数字的含义。

```bash
reme list_tags path=remefs://project/mailer order_by=file_count page_size=1
```

给上面的两份笔记加好标签并等索引刷新后，第一页的结果如下。

```json
{
  "total_tags": 2,
  "total_pages": 2,
  "page": 1,
  "range": [1, 1],
  "items": [["mail", 2]]
}
```

- `["mail", 2]` 表示目录内有两份可读笔记带 `mail` 标签。同一份文件中重复的标签只计一次。一份文件可以有多个标签，所以把各标签的文件数相加可能重复统计文件。
- `total_tags` 是不同标签的总数。`page_size=1` 表示每页放一个标签，所以共有两页。`range` 是本页标签在排序结果中的起止序号，从 1 开始，包含两端。
- 省略 `order_by` 时按标签名升序排列。`order_by=file_count` 默认从多到少，传 `order=asc` 从少到多。文件数相同时，始终按标签名升序排列。

保留路径、排序和每页数量，只把 `page` 改成 2，就能看到 `["retry", 1]`。要找出这份笔记，把标签名交给 `search` 并沿用相同路径。

```bash
reme list_tags path=remefs://project/mailer order_by=file_count page_size=1 page=2
reme search path=remefs://project/mailer 'tags=["retry"]'
```

如果已经知道路径，可以直接查看单篇笔记的标签。此时 `mail` 和 `retry` 的文件数都是 1。

```bash
reme list_tags path=remefs://project/mailer/tue.md
```

若 `items` 为空、`range` 为 `[0, 0]`，先看 `total_pages`。页码超出总页数时，换回有效页。总页数为 0 时，检查路径、读取权限和文件头。刚写入的标签可能要等[索引刷新](../memory_search.md#refresh)才会出现。

## 标签怎样变成候选文件

[Python 标签索引](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/tag/local.py)读取文件头中配置的标签数组，默认字段名是 `memory_tags`。正文里的同名词不会增加计数。索引会统一大小写、用下划线连接空白分隔的词并去重。例如 `Mail Retry` 和 `mail_retry` 归为同一个标签。默认每份文件只索引前 3 个有效且不同的标签，单个标签最长 64 个字符。

索引保存两张表。一张从路径查标签，用于移除旧关系。另一张从标签查路径，用于计算并集或交集。只修改正文时，文件头的摘要值不变，索引可以复用原标签并更新文件版本。

只查标签时，服务按可读的现存文件分页。再加 `query=accepted` 时，[组合检索](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/search.py)要求两个索引使用同一存储，并在[全文排名](./full_text.md)前核对候选版本。这样，标签不符的文件不会占用结果名额。

## 两个人同时改标签怎么办

多人编辑时，读笔记前先在 [Python](../python.md) 中用 `reme.stat(path).version` 取版本，再把它作为 `expected_version` 传给 `update_frontmatter`。只改正文也会改变版本。

发生冲突时，HTTP CLI 的完整响应（`cli_json=true`）中，`metadata.file_system.error.code` 为 `file_conflict`。如果服务端读取文件时发现版本已经过期，`error.details.current_version` 会给出当时读到的版本。确定要覆盖整组标签时，可用这个版本重试。如果标签取决于已有标签或正文，先取最新版本、重读笔记，再提交完整标签列表。服务端会保留正文，无需回传。
