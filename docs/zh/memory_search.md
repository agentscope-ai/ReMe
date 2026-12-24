# 搜索笔记

<a id="搜索记忆"></a>只记得几个词时，用 `search` 找相关笔记。要引用原文，用 `grep` 或 `rg` 核对文件和行号。要了解团队最后的决定，直接[查项目摘要](./context.md#examples)。

下面用[快速开始的两份笔记](./quick_start.md#notes)。周一写的是 `timeout`，周二用的是 `timed out`。两条命令分别能找出哪一篇？

```bash
reme search query=timeout path=remefs://project/mailer limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

第一条查[后台维护的索引](#refresh)，刚写完时可能要稍等再试。第二条直接读文件。索引就绪后，第一条查到 `mon.md`，第二条找到 `tue.md`。换个说法就可能搜不到，所以遇到空结果时，先换一个有把握的词，比如 `accepted`。

![全文、标签和链接图索引都来自笔记。上下文索引读取 SUMMARY.md](../figure/reme5/index.svg)

## 按线索选择工具 {#indexes}

| 已知线索 | 工具 | 适合确认什么 |
| --- | --- | --- |
| 原文写法 | [Shell](./shell.md) 的 `rg -n` 或 `grep -n` | 当前文件的准确行号 |
| 关键词 | `search query=…` | [全文索引](./indexes/full_text.md)找出的相关段落 |
| 主题 | `list_tags`、`search tags=…` | [标签索引](./indexes/tags.md)归在同一主题下的不同写法 |
| 文件路径 | `traverse` | [链接图索引](./indexes/links.md)记录的出链与反链 |
| 会话、项目、全局或插件记忆 | `list_context` | [上下文索引](./indexes/context.md)收录的摘要正文 |

`file_system` 和 `default` 都对项目、会话、全局及插件记忆维护全文、标签、链接图和上下文索引。`resource/` 下的会话原文不参与笔记全文排名。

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

给笔记加标签会在开头插入几行，原来第 2 行的待办就会往后移。先把快速开始的两份笔记复制到单独的 `mail-tags` 目录，后面只改副本。

```bash
reme shell <<'SH'
src=remefs://project/mailer
dst=remefs://project/mail-tags
mkdir "$dst" && cp "$src/mon.md" "$src/tue.md" "$dst"
SH
```

**目录已存在或复制失败时先停下来。** 先[查看文件头](./memory_files.md#list-frontmatter)，确认副本是自己的练习文件，或换一个新目录。后面的命令会替换标签列表。两篇都讲邮件，只有周二提到重试测试。

```bash
reme update_frontmatter path=remefs://project/mail-tags/mon.md \
  key=memory_tags 'value=["mail"]'
reme update_frontmatter path=remefs://project/mail-tags/tue.md \
  key=memory_tags 'value=["mail","retry"]'
```

等索引刷新后，用 [`list_tags`](../../reme/steps/index/list_tags.py) 看项目里有多少篇笔记带这些标签。`mail` 对应两篇，`retry` 对应一篇。

```bash
reme list_tags path=remefs://project/mail-tags
```

| 你想找什么 | 条件 | 这两篇里能找到谁 |
| --- | --- | --- |
| 邮件或重试相关的笔记 | `tag_match=any`，默认 | 周一和周二 |
| 同时带两个标签 | `tag_match=all` | 只有周二 |
| 提到服务端已接收的邮件笔记 | `tags` 加 `query=accepted` | 周二的原文片段 |

```bash
reme search path=remefs://project/mail-tags 'tags=["mail","retry"]' tag_match=all
reme search path=remefs://project/mail-tags 'tags=["mail"]' query=accepted
```

注意第二条的行号。加了文件头以后，正文不再从第 1 行开始。核对原文时按这次搜索返回的新行号来。

只想列出文件时，省略 `query` 和 `context_lines`。下面每页只看一篇，直接翻到第二页。

```bash
reme search 'tags=["mail","retry"]' path=remefs://project/mail-tags limit=1 page=2
```

默认按路径排列，`items` 里应该有 `tue.md`。`total_files` 和 `total_pages` 都是 2。只按标签查时，`limit` 最大为 1000。

## 哪些结论引用了这份证据？ {#links}

回到原来的 `mailer` 目录。假如周二的测试记录有误，要改哪些结论？先在演示目录里新建一篇引用它的笔记。文件已经存在时，先看内容，不要覆盖。

```bash
reme shell <<'SH'
echo 'Keep one retry. See [server log](tue.md).' |
  tee --create-only remefs://project/mailer/decision.md
SH
```

等索引刷新后，从两头各走一步。

```bash
reme traverse path=remefs://project/mailer/decision.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

- `forward` 问“这份决定引用了谁”，应该找到 `tue.md`。
- `backward` 问“谁引用了周二的记录”，应该找到 `decision.md`。如果[项目摘要](./quick_start.md#summary)也引用了它，还能看到 `SUMMARY.md`。

[`traverse`](../../reme/steps/index/traverse.py) 跟着笔记里实际写下的链接走。两篇文章都提到邮件，还不足以建立引用。要查项目现在的决定，用 `reme list_context type=project project_name=mailer`。刚才写的是普通笔记，只有[符合要求的摘要](./indexes/context.md)才会出现在这里。

## 结果太多或没找到时 {#refine}

回到 `mail-tags` 的副本。周二笔记有 `retry` 标签，正文里写的是 `timed out`。下面第一条查询限定了标签，又要求正文中出现 `timeout`，因此在这两份示例笔记里查不到结果。第二条保留标签，改用能确认邮件已接收的 `accepted`，就能找到周二的记录。

```bash
reme search path=remefs://project/mail-tags 'tags=["retry"]' query=timeout
reme search path=remefs://project/mail-tags 'tags=["retry"]' query=accepted
```

| 遇到的情况 | 下一步 |
| --- | --- |
| 很多文件只匹配一个常见词 | 用 `path` 限定目录，或加上已知标签。多个关键词仍允许部分命中。 |
| 需要同时满足多个标签 | 用 `tag_match=all`。想放宽条件时改为 `any`。 |
| 只按标签查，`items` 为空 | 先看 `total_pages`。页码越界时回到有效页。总页数为 0 时，用同一目录的 `list_tags` 核对标签。 |
| 只改了文件头，正文搜索找不到新值 | `query` 检索正文。用 `tags` 查已索引的标签，其他自定义字段直接查原文件。 |
| 刚修改过文件，或看到 `Index rebuilding` | 先直接读原文件。需要检索时，等[索引刷新](#refresh)或重建完成后重试。 |

## 什么时候能查到变更 {#refresh}

急着核对刚才的修改，先用 `cat` 读文件，或用 `list_frontmatter` 看标签。文件已经保存，但[搜索](../../reme/steps/index/search.py)还看不到时，运行下面的命令。

```bash
reme health_check cli_json=true
```

在 `metadata.health.components` 里找 `keyword_index`、`tag_index`、`file_graph` 或 `context_index`。对应组件的 `index_ready=false` 表示还没准备好。已经就绪也可能有刚改过的文件还在排队。

用 ReMe 写入的改动会通知[后台维护任务](../../reme/steps/index/maintenance.py)。用外部编辑器直接改 Local 文件，可能要等服务下次核对目录。各个索引不一定同时更新，详见[索引架构](./indexes/overview.md)。

## 搜到旧决定了，还能照着做吗？ {#decision}

再假设项目后来补了两条测试记录。周二用同一个 ID 重试只投递了一次，周三重启后却投递了两次。哪一句更接近今天要做的决定？先把证据和当前约定分开查。

```bash
reme search query=retry path=remefs://project/mailer
reme list_context type=project project_name=mailer
```

第一条按相关性排序，排在前面的笔记可能写得很早。第二条读已经写好的项目摘要。**查询不会替你判断哪条记录更新，也不会改写摘要。**

- 没有摘要时，先读最相关的两份笔记。你可以[自己写一份](./quick_start.md#summary)，也可以[绑定项目](./project_memory.md#bind)，让后续对话参与整理。
- 摘要和测试结果对不上时，回到[引用的原文](./context.md#evidence)，核对测试条件。确认是旧结论后，再[修改对应内容](./memory_files.md#patch)，把“重启后”这个条件写清楚。
