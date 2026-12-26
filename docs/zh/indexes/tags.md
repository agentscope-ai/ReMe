# 标签索引

周一用 `timeout` 描述故障，周二写的是 `timed out`。给两篇笔记加上相同的 `mail` 标签，就能把它们一起找出来。

![mail 包含两篇笔记，retry 只包含周二。任一标签命中返回两篇，全部命中只返回周二](../../figure/reme5/tags.svg)

## 标签怎样变成候选文件

[标签索引](../../../reme/components/index/tag/local.py)默认读取文件头的 `memory_tags`，忽略正文中的同名词。`Mail Retry` 和 `mail_retry` 归为同一个标签。索引双向记录文件和标签的关系。

```text
mon.md → mail          mail  → mon.md, tue.md
tue.md → mail, retry   retry → tue.md
```

删掉周二的 `retry` 标签时，只需更新这条关联。只改正文时，保留标签并更新版本。

[默认上限](../../../reme/components/index/tag/base.py)是每个标签 64 个字符、每篇笔记 20 个标签。直接编辑文件时索引取前 20 个有效且不同的标签。通过 `update_frontmatter` 写入时，规范化并去重后仍超限会被拒绝。

空白合并为下划线后、大小写折叠后，标签都要满足长度上限。例如上限为 6 时，`Straße` 折叠为 7 个字符的 `strasse`，不会进入索引。`list_tags` 返回的每个标签都可以直接用于搜索。

## 比较任一命中和全部命中

先完成[搜索笔记中的标签练习](../memory_search.md#tags)，在 `mail-tags` 副本上比较两种条件。

```bash
reme list_tags path=remefs://project/mail-tags
reme search 'tags=["mail","retry"]' tag_match=any path=remefs://project/mail-tags
reme search 'tags=["mail","retry"]' tag_match=all path=remefs://project/mail-tags
```

| 查询 | 两份示例文件的结果 |
| --- | --- |
| `list_tags` | `mail` 有 2 份文件，`retry` 有 1 份 |
| `any`，默认值 | 带其中一个标签就行，返回 `mon.md` 和 `tue.md` |
| `all` | 两个标签都要有，只返回 `tue.md` |

使用 `tag_match=all` 时，只要有一个标签超过长度上限，或不含任何字母、汉字或数字，查询就会返回空结果。例如，查询 `["mail","💡"]` 时，`all` 找不到任何笔记，`any` 则会返回两篇笔记。加上关键词查询时也遵循这条规则。

按关键词搜索时，省略 `tags` 或传入 `tags=[]` 都会取消标签限制。传入 `tags=["   "]` 时，唯一的标签只含空格，`all` 和 `any` 都找不到文件。

## 用 list_tags 查看标签和文件数 {#list-tags}

按文件数排序，每页显示一个标签。

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1
```

```json
{
  "total_tags": 2,
  "total_pages": 2,
  "page": 1,
  "range": [1, 1],
  "items": [["mail", 2]]
}
```

- `["mail", 2]` 表示两份可读文件都带 `mail`。同一文件的重复标签只计一次，一篇笔记可以计入多个标签。
- `total_tags` 是不同标签数。`range` 从 1 开始，包含首尾。
- 默认按标签名升序。`order_by=file_count` 默认降序，可用 `order=asc` 反转，数量相同时始终按标签名升序。

第二页应是 `["retry", 1]`。用 `search` 找到对应文件。

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1 page=2
reme search path=remefs://project/mail-tags 'tags=["retry"]'
```

只查周二的笔记时，两个标签的计数都为 1。

```bash
reme list_tags path=remefs://project/mail-tags/tue.md
```

## 为什么标签要在全文排名之前过滤？

两份正文都包含 `mail`，但只有周二带有 `retry` 标签。将返回上限设为一份，看看哪份文件能参与排名。

```bash
reme search query=mail 'tags=["retry"]' path=remefs://project/mail-tags limit=1 context_lines=0
```

[组合检索](../../../reme/steps/index/search.py)要求标签与全文索引使用同一存储。它先按标签把候选集合缩小到 `tue.md`，再交给[全文索引](./full_text.md)排名。若标签已经更新、全文索引仍持有旧版本，组合查询会暂时跳过版本不一致的文件。稍后重查即可。添加文件头后，请以返回的实际行号为准。

[标签索引](../../../reme/components/index/tag/local.py)只统计指定路径下、调用者可读且内容仍与索引一致的文件。两名权限不同的调用者即使查询同一个目录，看到的标签数也可能不同。

## 两个人同时改标签怎么办

先用 [Python](../python.md) 的 `json.loads(reme.stat("--json", path))["version"]` 取版本，再读取笔记。调用 [`update_frontmatter`](../memory_files.md#frontmatter) 时传入 `expected_version` 和完整标签数组。发生 `file_conflict` 后，重新获取版本、读取并合并已有标签，再提交。修改正文也会改变版本。
