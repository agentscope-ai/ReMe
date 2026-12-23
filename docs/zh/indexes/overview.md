# 索引架构

刚写完周二的笔记，`cat` 能读到原文，`search` 却搜不到。过一会儿能搜到了，`list_context` 还是空的。哪里出了问题？

这两种情况都可能很正常。**搜原文要等索引更新，查项目结论还得先有人写下摘要。** 下面用同一份笔记看看四种索引各管什么。

## 一份笔记能回答哪些问题？

用[体验记忆](../quick_start.md#notes)的两份笔记开始，先保留原始文件。后面几篇会依次给它们添加标签、建立引用，最后写下项目决定。

| 想查什么 | 索引保留的线索 | 查询入口 |
| --- | --- | --- |
| 谁记录了 `accepted`？ | [全文索引](./full_text.md)记录正文中的词及其位置 | `search query=accepted` |
| 哪些笔记都在讨论邮件？ | [标签索引](./tags.md)关联文件头标签和路径 | `list_tags`、`search tags=…` |
| 修改周二的记录会影响哪些结论？ | [链接图索引](./links.md)保留引用的来源、目标和锚点 | `traverse` |
| 团队最终决定重试几次？ | [上下文索引](./context.md)按记忆范围组织已有摘要 | `list_context` |

[内置配置](../../../reme/builtin/config/file_system.yaml)让四类索引扫描会话、项目、全局和插件记忆目录中的 Markdown 文件。原始会话所在的 `resource/` 不在这些目录里。上下文索引还要求文件名和目录层级符合摘要规则。

## 一次写入如何变成可检索的内容？

以通过 ReMe 修改 `project/mailer/tue.md` 为例。

1. **通知索引。** 保存笔记后，[文件系统](../../../reme/components/file_system/service.py)告诉相关索引，哪个目录里的哪个文件变了。索引和存储后端自己生成的内部文件会被跳过，以免每次更新又触发下一次更新。
2. **合并路径。** 每个[索引组件](../../../reme/components/index/base.py)单独记录待处理路径。同一文件连续改三次，队列里只需保留一个路径。维护任务稍后读取该路径的当前版本。
3. **一起处理刚才的改动。** `index.changes` 会叫醒后台任务 `refresh_indexes`。默认把 0.25 秒内接连来的通知合在一起处理。排队和读文件还要花时间，所以 0.25 秒后不一定就能搜到。[后台任务](../../../reme/steps/index/maintenance.py)依次更新各个索引，条件相同的索引可以共用文件清单和已经读好的内容。
4. **只更新变了的部分。** [ReMe](../../../reme/components/index/source.py) 会记下正文从第几行开始，再给文件头和正文各算一个用来判断内容是否变化的值（哈希）。比如你只改了标签，正文里的链接没变，链接图就能沿用原来的记录。各个索引分别更新，所以可能有短暂的一段时间，新标签已经能查到，其他改动还搜不到。

## 刷新、核对和重建有什么区别？

| 机制 | 触发场景 | 做多少工作 |
| --- | --- | --- |
| 增量刷新 | 经 ReMe 写入、移动、删除文件或修改元数据 | 处理排队路径，更新或移除对应记录 |
| 版本核对 | 启动、定期检查、整棵目录变化或队列溢出 | 对照工作区清单和索引记录，识别新增、修改和删除 |
| 重建 | 缺少可用快照或快照校验失败 | 从源文件重新生成相应索引 |

用外部编辑器直接修改 Local 文件时，服务可能没有收到变更通知。默认的 `reconcile_indexes` 在启动时和每天 03:00 核对源文件。单个索引的待处理路径超过默认上限 8,192 时，也会转为核对，避免队列无限增长。

重启时，服务先尝试恢复[索引快照](../../../reme/components/index/snapshot.py)。全文索引还要恢复 [Rust 倒排数据](../../../reme/components/index/keyword/snapshot.py)。快照能节省重复计算，但还原笔记、标签或项目决定仍需要源文件。重建索引也不会让模型重新整理会话。

如果嵌入式应用关闭了定时调度，[查询步骤](../../../reme/steps/index/search.py)会在查询前核对所需索引。例如只按标签搜索时，仅核对标签索引。

## 文件能读到，为什么查不到？

先检查服务和索引状态，再核对原文与检索范围。

```bash
reme health_check cli_json=true
reme shell cmd="cat remefs://project/mailer/tue.md"
reme search query=accepted path=remefs://project/mailer
```

在 [`metadata.health.components`](../../../reme/steps/system/health_check.py) 中，`is_started` 表示组件已启动，`index_ready` 表示已有可用的索引快照。即使两者都为真，最近一次编辑也可能仍在排队。

如果返回 `Index rebuilding`，等相关索引就绪后再查。如果搜索有命中而项目摘要为空，先检查 `project/mailer/SUMMARY.md` 是否已创建。更多查询示例见[索引与检索手册](../memory_search.md)。
