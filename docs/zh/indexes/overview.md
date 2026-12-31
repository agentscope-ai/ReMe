# 索引架构

刚保存的笔记用 `cat` 能读到，`search` 却搜不到，通常是索引还在更新。等搜索有了结果，`list_context` 仍可能为空，因为它只查询已写好的摘要。

![全文、标签和链接图索引都来自笔记。上下文索引读取 SUMMARY.md](../../figure/reme5/index.svg)

## 一份笔记能回答哪些问题？

从[两份邮件笔记](../quick_start.md#notes)开始。保留原文，用副本练习标签，在项目目录中另建引用和摘要。

| 想查什么 | 索引保留的线索 | 查询入口 |
| --- | --- | --- |
| 谁记录了 `accepted`？ | [全文索引](./full_text.md)记录正文中的词及其位置 | `search query=accepted` |
| 哪些笔记都在讨论邮件？ | [标签索引](./tags.md)关联文件头标签和路径 | `list_tags`、`search tags=…` |
| 修改周二的记录会影响哪些结论？ | [链接图索引](./links.md)保留引用的来源、目标和锚点 | `traverse` |
| 团队最终决定重试几次？ | [上下文索引](./context.md)按记忆范围组织已有摘要 | `list_context` |

[文件系统插件](../../../reme/plugins/file_system/plugin.yaml)让四类索引扫描会话、项目、全局和插件记忆目录中的 Markdown 文件。原始会话所在的 `resource/` 不在这些目录里。上下文索引还要求文件名和目录层级符合摘要规则。

## 一次写入如何变成可检索的内容？

1. **记录路径。** 经 ReMe 保存 `project/mailer/tue.md` 后，[文件系统](../../../reme/plugins/file_system/components/file_system/service.py)通知有关的[索引](../../../reme/plugins/file_system/components/index/base.py)。每个索引只排队一次这个路径，跳过内部文件。
2. **合并处理。** `index.changes` 唤醒 `refresh_indexes`。默认合并 0.25 秒内的通知。[维护任务](../../../reme/plugins/file_system/steps/maintenance.py)依次处理各索引，可共用文件清单和内容。排队和读文件另需时间。
3. **按变化更新。** 同一批次、同一授权范围内，索引在内存限额内共用[读取和解析结果](../../../reme/plugins/file_system/components/index/source.py)。整份原文的摘要用于核对内容。仅修改标签时，全文索引可复用分词结果，链接图也可复用链接。各索引独立发布，可能短暂不同步。

例如，`touch` 只修改时间。查询时如果文件大小没变、变更标识不同，ReMe 会核对文件内容。摘要相同的文件可以立即命中。重建时遇到读取冲突，会保留上一次发布的快照并安排重试。

## 刷新、核对和重建有什么区别？

| 机制 | 触发场景 | 做多少工作 |
| --- | --- | --- |
| 增量刷新 | 经 ReMe 写入、移动、删除文件或修改元数据 | 处理排队路径，更新或移除对应记录 |
| 核对 | 启动、定时核对、目录变化或队列溢出 | 可靠标识未变时跳过读取，否则核对原文。完整扫描后才按缺失路径处理删除 |
| 重建 | 缺少可用快照或快照校验失败 | 从源文件重新生成相应索引 |

外部编辑器改动 Local 文件时可能没有通知。`reconcile_indexes` 默认在启动时和每天 UTC 03:00 核对文件。单个索引排队路径超过 8,192 条时也会转为核对。

扫描时会跳过符号链接和特殊文件。如果已索引的笔记变成链接，核对时会移除旧记录，不读取链接目标。Shell 仍会拒绝通过链接访问文件。

文件名含反斜杠、换行或编码后的 URI 超过 4096 字节时，扫描会记录并跳过该项。普通文件操作仍按原规则校验路径。单个文件超过 `max_file_bytes` 时，索引会跳过该文件。目录读取不完整或总读取预算耗尽时，索引会报告错误，保留原快照并等待重试。

启动时优先恢复[索引快照](../../../reme/plugins/file_system/components/index/snapshot.py)及 [Rust 倒排数据](../../../reme/plugins/file_system/components/index/keyword/snapshot.py)。重建只读取源文件，无需模型。

如果嵌入式应用关闭了定时调度，[查询步骤](../../../reme/plugins/file_system/steps/search.py)会在查询前核对所需索引。例如只按标签搜索时，仅核对标签索引。

## 文件能读到，为什么查不到？ {#missing}

```bash
reme health_check --json
reme shell cmd="cat remefs://project/mailer/tue.md"
reme search query=accepted path=remefs://project/mailer
```

`answer.ready` 表示工作进程就绪。索引重建或有更新排队时，搜索可能暂时看不到已有的文件。先用 Shell 读取原文，再用相同关键词重新查询。
