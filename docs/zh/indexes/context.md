# 上下文索引

“服务器收到邮件了吗？”用 `search query=accepted` 找周二的原文。“团队最后决定重试几次？”用 `list_context` 看项目摘要。

**人或 Context Agent 先写下结论，索引再帮你找到它。** 每次查摘要时都不用再问模型。

![目录识别会话，Markdown 正文提供摘要](../../figure/reme5/context.svg)

## 从两份原文到一条项目决定

如果只创建了[两份笔记](../quick_start.md#notes)，即使已经添加标签和引用，下面的 `project.items` 仍为空。

```bash
reme list_context type=project project_name=mailer
```

如果已完成[保存项目摘要](../quick_start.md#summary)，直接查看结果。否则，在这个演示工作区中创建摘要。`--create-only` 会拒绝覆盖已有文件。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
echo 'Keep one retry until we test deduplication. See [evidence](tue.md).' |
  tee --create-only "$dir/SUMMARY.md"
SH
```

等[刷新](./overview.md)完成后再运行同一条查询。`project.items` 中的这一项把结论和证据连在一起。

```json
{
  "project_name": "mailer",
  "path": "remefs://project/mailer",
  "summary": "Keep one retry until we test deduplication. See [evidence](tue.md)."
}
```

`path` 指向目录。把 `summary` 中的相对链接 `tue.md` 接到这个目录，就能[读取原始记录](../shell.md)。此时反查 `tue.md` 的[入链](./links.md#traverse)，也会多出 `SUMMARY.md` 这条来源。

## 哪些文件能作为摘要？

[路径识别规则](../../../reme/schema/context.py)先检查文件名 `SUMMARY.md`，再按配置的根目录和层级确定身份。以下路径相对于 `remefs://`，使用默认目录名。

| 范围 | 示例路径 | 从目录提取的字段 |
| --- | --- | --- |
| 会话 | `session/codex/mail-42/SUMMARY.md` | `harness`、`session_id` |
| 项目 | `project/mailer/SUMMARY.md` | `project_name` |
| 全局 | `global/SUMMARY.md` | 无附加字段 |
| 插件 | `plugin/auto-finance/SUMMARY.md` | `agent_name` |

把摘要放进 `project/mailer/notes/SUMMARY.md` 会多出一层目录。即使正文相同，也不能作为 `mailer` 的项目摘要。[索引组件](../../../reme/components/index/context/local.py)会保留空文件的版本信息，方便下次核对，但只有去掉首尾空白后仍有正文、且不带 YAML 文件头的摘要才进入查询结果。标签和描述可以写在同目录的主题笔记里。

## 查询时如何筛选和翻页？

假设你只查 `mailer` 项目。[ReMe](../../../reme/steps/context/list_context.py) 先检查参数，再找出项目名匹配、你也有权读取的摘要。返回结果前还会核对文件版本。如果摘要已删除，或者原文已经变了，ReMe 就先跳过这条记录，安排更新索引。会话、项目、全局和插件的摘要各自筛选。

- 会话按摘要修改时间从新到旧排列，时间相同再按路径排列。其他范围按路径排列。
- `group_by=harness` 先统计可见会话数，再对来源分组分页。此时 `total` 是来源数量，`session_count` 才是每个来源的会话数。
- `page` 从 1 开始，`limit` 默认和上限都是 20。没有指定 `type` 时，各范围分别分页。

下面的查询各自独立。只有邮件项目示例时，其他范围可能为空。

```bash
reme list_context type=session harness=codex limit=5
reme list_context group_by=harness
reme list_context type=global
reme list_context type=plugin agent_name=auto-finance
```

## 查不到结果时

先核对目录深度、文件头、读取权限和[索引状态](./overview.md)。`file_system` 和 `default` 均能查询已有摘要。要从新对话自动生成摘要，请按[体验上下文](../quick_start_context.md)配置模型，再检查[采集](../connector.md)和[处理进度](../context_agent.md)。

查询已有摘要无需重新读取会话日志或项目绑定。清理日志、解除项目绑定后，留在原目录的有效摘要仍可能被查到。想继续找某个主题，可以把[返回的目录](../context.md#list-context)传给 `list_frontmatter`。
