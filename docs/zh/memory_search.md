# 从线索查回原文

在[快速开始](./quick_start.md)的工作区里，周一写的是 `timeout`，周二用的是 `timed out`。试着分别找出两段。

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

![全文、标签和链接图索引都来自笔记。上下文索引还会读取会话活动信息](../figure/reme5/index.svg)

## 按线索选择工具 {#indexes}

| 已知线索 | 工具 | 适合确认什么 |
| --- | --- | --- |
| 原文写法 | [Shell](./shell.md) 的 `rg -n` 或 `grep -n` | 当前文件的准确行号 |
| 关键词 | `search query=…` | [全文索引](./indexes/full_text.md)找出的相关段落 |
| 主题 | `list_tags`、`search tags=…` | [标签索引](./indexes/tags.md)归在同一主题下的不同写法 |
| 文件路径 | `traverse` | [链接图索引](./indexes/links.md)记录的出链与反链 |
| 会话、项目或全局范围 | `list_context` | [上下文索引](./context.md)关联的活动和概览 |

`file_system` 在 `project/` 下维护全文、标签和链接图索引。`default` 把这三类索引扩展到会话和全局笔记，并启用上下文索引。`resource/` 下的会话原文不参与笔记全文排名。

## 怎么选搜索条件 {#search}

`search` 只查可读且已建立索引的 Markdown 笔记。`path` 可以指定一份文件或一个目录，目录包含子目录。`limit` 默认是 5，按文件计数，同一文件中的多段命中只占一个名额。

| 想找什么 | 传入的参数 | 返回结果 |
| --- | --- | --- |
| 正文里提到某件事的地方 | `query`，可加 `context_lines` | 按相关性排列的文件路径、原文行号和片段 |
| 某个主题下的原文 | `query` 和 `tags` | 先筛选文件，再在这些文件里按关键词排名 |
| 带标签的文件清单 | 只传 `tags`，可加 `page` | 按路径排列的文件及其标签，还有总文件数和总页数 |

## 从关键词找到原文 {#evidence}

想知道邮件有没有送到服务器，可以选笔记里可能出现的两个词 `mail accepted`。检索代码或日志时，优先选完整的函数名、错误码或有辨识度的短语。默认分词会保留 `send_mail` 这样的标识符，单独查 `mail` 可能找不到它。

下面只看排名第一的笔记，先把 `context_lines` 设为 0，方便定位命中行。

```bash
reme search query="mail accepted" path=remefs://project/mailer limit=1 context_lines=0
```

使用快速开始中还没添加文件头的笔记，预期会看到下面这段原文。

```text
remefs://project/mailer/tue.md
[1-1] The server accepted mail 42 before the client timed out.
```

周二的笔记写的是 `accepted mail`，词序和查询相反，仍然能命中。两词在同一行出现，周二的笔记排在只提到 `mail` 的周一笔记前面。需要核对连续原文时，用 [Shell](./shell.md) 的 `rg`。

`[1-1]` 表示片段从原文件第 1 行开始，到第 1 行结束。想知道后面还安排了什么，复制返回的路径，接着读到第 3 行。

```bash
reme shell cmd="sed -n '1,3p' remefs://project/mailer/tue.md"
```

也可以在查询时保留上下文。`context_lines` 默认前后各取 2 行，相邻或重叠的片段会合并。此时 `[1-3]` 表示展示了三行，关键词可能只出现在其中一行。传了 `query` 就省略 `page`。

## 用标签缩小范围 {#tags}

想同时找到 `timeout` 和 `timed out`，可以给两份笔记都加上 `mail` 标签。按[标签示例](./indexes/tags.md)写入，等待刷新后，用下面的组合查询找出提到服务器接收邮件的那一篇。

```bash
reme search query=accepted 'tags=["mail"]'
```

结果应包含 `remefs://project/mailer/tue.md` 和 `The server accepted mail 42 before the client timed out.`。添加文件头后，正文的行号会后移。要追踪哪些笔记引用了这个结论，试试[反向查询](./indexes/links.md)。更多调用方式见[索引 Skill](./reference/skills.md)。

只想知道哪些文件带标签时，省略 `query` 和 `context_lines`。默认匹配任一标签，`tag_match=all` 要求同一份笔记包含所有指定标签。这个条件只作用于标签。

```bash
reme search 'tags=["mail","retry"]' path=remefs://project/mailer limit=1 page=2
```

在上面的两份示例笔记中，每页一份，第 2 页的 `items` 列出 `tue.md` 及其标签。`total_files` 和 `total_pages` 都为 2。仅按标签查询时，`limit` 最大为 1000。

## 结果太多或没找到时 {#refine}

例如，周二笔记有 `retry` 标签，正文里写的是 `timed out`。下面第一条查询限定了标签，又要求正文中出现 `timeout`，因此在这两份示例笔记里查不到结果。第二条保留标签，改用能确认邮件已接收的 `accepted`，就能找到周二的记录。

```bash
reme search path=remefs://project/mailer 'tags=["retry"]' query=timeout
reme search path=remefs://project/mailer 'tags=["retry"]' query=accepted
```

| 遇到的情况 | 下一步 |
| --- | --- |
| 很多文件只匹配一个常见词 | 用 `path` 限定目录，或加上已知标签。多个关键词仍允许部分命中。 |
| 需要同时满足多个标签 | 用 `tag_match=all`。想放宽条件时改为 `any`。 |
| 只按标签查，`items` 为空 | 先看 `total_pages`。页码越界时回到有效页。总页数为 0 时，用同一目录的 `list_tags` 核对标签。 |
| 只改了文件头，正文搜索找不到新值 | `query` 检索正文。用 `tags` 查已索引的标签，其他自定义字段直接查原文件。 |
| 刚修改过文件，或看到 `Index rebuilding` | 先直接读原文件。需要检索时，等[索引刷新](#refresh)或重建完成后重试。 |

## 什么时候能查到变更 {#refresh}

通过 ReMe 修改文件时，文件系统会通知索引。`refresh_indexes` 处理排队的变更。`reconcile_indexes` 在启动时和定期运行时核对源文件版本，补上遗漏、更新与删除。用外部编辑器修改文件，可能要等到下一次核对。
