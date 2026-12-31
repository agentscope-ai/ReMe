# 标签索引

周一用 `timeout` 描述故障，周二写的是 `timed out`。给两篇笔记加上相同的 `mail` 标签，就能把它们一起找出来。

![mail 包含两篇笔记，retry 只包含周二。任一标签命中返回两篇，全部命中只返回周二](../../figure/reme5/tags.svg)

## 标签怎样变成候选文件

[标签索引](../../../reme/plugins/file_system/components/index/tag/local.py)默认读取文件头的 `memory_tags`，忽略正文中的同名词。`Mail Retry` 和 `mail_retry` 归为同一个标签。索引双向记录文件和标签的关系。

```text
mon.md → mail          mail  → mon.md, tue.md
tue.md → mail, retry   retry → tue.md
```

从周二的笔记删除 `retry` 只会解除这一条关联。只改正文会更新内容摘要，复用原来的标签。

[默认上限](../../../reme/plugins/file_system/components/index/tag/base.py)是每个标签 64 个字符、每篇笔记 20 个标签。直接编辑文件时索引取前 20 个有效且不同的标签。通过 `update_frontmatter` 写入时，规范化并去重后仍超限会被拒绝。

空白合并为下划线后、大小写折叠后，标签都要满足长度上限。例如上限为 6 时，`Straße` 折叠为 7 个字符的 `strasse`，不会进入索引。`list_tags` 返回的每个标签都可以直接用于搜索。

## 标签不能入库时，交集和并集有何不同？

先在[搜索练习](../memory_search.md#tags)中给副本加标签。`mail` 命中两篇，`retry` 只命中周二。现在把第二个条件换成不含字母或数字的标签。

```bash
reme search 'tags=["mail","💡"]' tag_match=any path=remefs://project/mail-tags
reme search 'tags=["mail","💡"]' tag_match=all path=remefs://project/mail-tags
```

`any` 取并集，`mail` 仍选出两篇。`all` 取交集，第二个条件无法命中，结果为空。超长标签同理。加上 `query` 后也先应用这个规则。

按关键词搜索时，省略 `tags` 或传 `[]` 可跳过标签过滤。ReMe 会去掉标签两端的空白，重复的标签只保留第一次出现的值。只要有一项为空或只含空白，整个请求就会失败。例如，传入 `["mail"," "]` 时，即使使用 `any` 也会返回 `invalid_request`。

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

[联合搜索](../../../reme/plugins/file_system/steps/search.py)要求两个索引使用同一存储。按可读路径筛选后，只有标签与正文的原文摘要一致的文件才参加[全文排名](./full_text.md)。这里仅有 `tue.md` 符合要求。如果两个索引暂时不同步，请等待刷新后重试。

[标签索引](../../../reme/plugins/file_system/components/index/tag/local.py)只统计指定路径下、调用者可读且内容仍与索引一致的文件。两名权限不同的调用者即使查询同一个目录，看到的标签数也可能不同。

## 两个人同时改标签怎么办

先用 `list_frontmatter` 读取现有标签，合并修改，再将 `path`、`key=memory_tags` 和完整数组 `value` 传给 [`update_frontmatter`](../memory_files.md)。它会保护本次读改写。两次命令之间不会锁定文件，多人协作时请核对保存结果。
