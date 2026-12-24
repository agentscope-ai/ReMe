# 标签索引

周一用 `timeout` 描述故障，周二写的是 `timed out`。给两篇笔记加上相同的 `mail` 标签，就能把它们一起找出来。

![mail 包含两篇笔记，retry 只包含周二。任一标签命中返回两篇，全部命中只返回周二](../../figure/reme5/tags.svg)

## 标签怎样变成候选文件

[标签索引](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/tag/local.py)读取文件头中配置的标签数组，默认字段名是 `memory_tags`。正文里的同名词不会增加计数。索引会统一大小写、用下划线连接空白分隔的词并去重。例如 `Mail Retry` 和 `mail_retry` 归为同一个标签。[默认配置](../../../reme/components/index/tag/base.py)中，每份文件最多收录 20 个不同标签，单个标签最长 64 个字符。直接编辑 Markdown 时，索引在[解析文件头](../../../reme/components/index/markdown.py)后选取前 20 个有效且不同的标签。通过 `update_frontmatter` 提交时，统一写法并去掉重复项后，标签数如果仍然超限，这次修改就会被拒绝。

ReMe 会记两份清单。一份记“这篇笔记有哪些标签”，方便改标签时删掉旧记录。另一份记“这个标签下有哪些笔记”，方便查出带任意一个标签或同时带多个标签的笔记。只改正文、没改文件头时，沿用原来的标签，更新文件版本就行。

以周二为例，更新前后可以从两个方向检查关系。如果后来移除 `retry`，索引会从该标签的路径集合里移除 `tue.md`，保留它与 `mail` 的关系。

```text
mon.md → mail          mail  → mon.md, tue.md
tue.md → mail, retry   retry → tue.md
```

## 比较任一命中和全部命中

先按[搜索记忆](../memory_search.md#tags)把两份演示笔记复制到 `mail-tags`。这里只修改副本。用 [`update_frontmatter`](../memory_files.md#frontmatter) 写入标签时，`key` 填索引配置的字段名，默认是 `memory_tags`。`value` 传完整的字符串数组，先合并要保留的标签，传 `[]` 可清空。标签在索引时统一写法，文件保留传入的值。

```bash
reme update_frontmatter path=remefs://project/mail-tags/mon.md key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mail-tags/tue.md key=memory_tags 'value=["mail","retry"]'
```

等[刷新](../memory_search.md#refresh)后运行下面三条命令。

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

## 用 list_tags 查看标签和文件数 {#list-tags}

想复用项目里常见的标签，先按文件数排序。下面只取第一名，方便看清每个数字的含义。

```bash
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1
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
reme list_tags path=remefs://project/mail-tags order_by=file_count page_size=1 page=2
reme search path=remefs://project/mail-tags 'tags=["retry"]'
```

如果已经知道路径，可以直接查看单篇笔记的标签。此时 `mail` 和 `retry` 的文件数都是 1。

```bash
reme list_tags path=remefs://project/mail-tags/tue.md
```

若 `items` 为空、`range` 为 `[0, 0]`，先看 `total_pages`。页码超出总页数时，换回有效页。总页数为 0 时，检查路径、读取权限和文件头。刚写入的标签可能要等[索引刷新](../memory_search.md#refresh)才会出现。

## 为什么标签要在全文排名之前过滤？

两份正文都包含 `mail`，但只有周二带有 `retry` 标签。将返回上限设为一份，看看哪份文件能参与排名。

```bash
reme search query=mail 'tags=["retry"]' path=remefs://project/mail-tags limit=1 context_lines=0
```

[组合检索](../../../reme/steps/index/search.py)要求标签与全文索引使用同一存储。它先按标签把候选集合缩小到 `tue.md`，再交给[全文索引](./full_text.md)排名。若标签已经更新、全文索引仍持有旧版本，组合查询会暂时跳过版本不一致的文件。稍后重查即可。添加文件头后，请以返回的实际行号为准。

[标签统计](../../../reme/steps/index/list_tags.py)也先过滤路径、读取权限和文件版本，再统计文件数。两名权限不同的调用者即使查询同一个目录，看到的标签数也可能不同。

## 两个人同时改标签怎么办

多人编辑时，读笔记前先在 [Python](../python.md) 中用 `json.loads(reme.stat(path))["version"]` 取版本，再把它作为 `expected_version` 传给 [`update_frontmatter`](../../../reme/steps/file_system/update_frontmatter.py)。只改正文也会改变版本。

发生冲突时，HTTP CLI 的完整响应（`cli_json=true`）中，`metadata.file_system.error.code` 为 `file_conflict`。如果服务端读取文件时发现版本已经过期，`error.details.current_version` 会给出当时读到的版本。确定要覆盖整组标签时，可用这个版本重试。如果标签取决于已有标签或正文，先取最新版本、重读笔记，再提交完整标签列表。服务端会保留正文，无需回传。
