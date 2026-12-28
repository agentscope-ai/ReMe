# 上下文索引

`search` 能找到周二的测试记录。要查团队决定重试几次，用 `list_context` 读取人或助手写好的摘要。查询无需调用模型。

![目录识别会话，Markdown 正文提供摘要](../../figure/reme5/context.svg)

## 从两份原文到一条项目决定

只有[两份笔记](../quick_start.md#notes)时，`project.items` 为空。按[快速开始](../quick_start.md#summary)写入项目摘要并等待[索引刷新](./overview.md)，再运行同一条查询。已有摘要时直接查询即可。

```bash
reme list_context type=project project_name=mailer
```

返回的条目包含目录和摘要正文。

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

`path` 指向目录。把 `summary` 中的相对链接 `tue.md` 接到这个目录，就能[读取原始记录](../shell.md)。此时反查 `tue.md` 的[入链](./links.md#traverse)，也会多出 `SUMMARY.md` 这条来源。

## 哪些文件能作为摘要？

[路径识别规则](../../../reme/plugins/file_system/documents/summary.py)先检查文件名 `SUMMARY.md`，再按配置的根目录和层级确定身份。以下路径相对于 `remefs://`，使用默认目录名。

| 范围 | 示例路径 | 从目录提取的字段 |
| --- | --- | --- |
| 会话 | `session/codex/mail-42/SUMMARY.md` | `harness`、`session_id` |
| 项目 | `project/mailer/SUMMARY.md` | `project_name` |
| 全局 | `global/SUMMARY.md` | 无附加字段 |
| 插件 | `plugin/auto-finance/SUMMARY.md` | `agent_name` |

把摘要放进 `project/mailer/notes/SUMMARY.md` 会多出一层目录。即使正文相同，也不能作为 `mailer` 的项目摘要。[索引组件](../../../reme/plugins/file_system/components/index/context/local.py)会保留空文件的来源摘要，方便下次核对，但只有去掉首尾空白后仍有正文、且不带 YAML 文件头的摘要才进入查询结果。标签和描述可以写在同目录的主题笔记里。

## 查询时如何筛选和翻页？

[查询步骤](../../../reme/plugins/file_system/steps/list_context.py)检查参数与读取权限。[索引](../../../reme/plugins/file_system/components/index/context/local.py)用可靠标识或原文摘要核对候选，跳过已删除或已变化的摘要并安排刷新。

- 会话按摘要修改时间从新到旧排列，时间相同再按路径排列。其他范围按路径排列。
- `group_by=harness` 先统计可见会话数，再对来源分组分页。此时 `total` 是来源数量，`session_count` 才是每个来源的会话数。
- `page` 从 1 开始，`limit` 默认和上限都是 20。没有指定 `type` 时，各范围分别分页。

按来源、项目或插件筛选的命令见[查询摘要](../context.md#list-context)。

## 查不到结果时

检查目录层级、文件头、读取权限和[索引状态](../memory_search.md#refresh)。需要自动生成摘要时，再查[采集进度](../connector.md#check)和[助手状态](../manage_agent.md#status)。

查询已有摘要无需重新读取会话日志或项目绑定。清理日志、解除项目绑定后，留在原目录的有效摘要仍可能被查到。想继续找某个主题，可以把[返回的目录](../context.md#list-context)传给 `list_frontmatter`。
