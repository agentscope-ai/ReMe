# 跨会话查询项目上下文

用 `default` 预设接续工作时，先运行 `reme list_context type=session limit=3`。从最近活跃的会话中找相关进展，无需配置项目。要确认长期偏好，直接查 `global`。要确认项目约定，直接查 `project`。

## 按场景选择参数 {#list-context}

下表每行是一次 `reme_list_context` 工具调用。CLI 使用同名参数，例如 `reme list_context type=session harness=codex limit=5`。

| 想知道什么 | 调用参数 | 看哪里 |
| --- | --- | --- |
| 怎样找回之前的工作？ | `{"type":"session","limit":3}` | 在 `session.items` 中按摘要挑选 |
| 上次工作停在哪？ | `{"type":"session","limit":1}` | 最近活跃的会话 |
| 最近的 Codex 会话有哪些？ | `{"type":"session","harness":"codex","limit":5}` | 该来源最近活跃的 5 次会话 |
| 哪些来源有会话 ID `mail-42`？ | `{"type":"session","session_id":"mail-42"}` | 每条会话的 `harness` |
| 要找的就是 Codex 中的 `mail-42` | `{"type":"session","harness":"codex","session_id":"mail-42"}` | 至多一条会话 |
| 用户有哪些跨项目偏好？ | `{"type":"global"}` | `global.items` |
| 哪些项目已有概览？ | `{"type":"project"}` | `project.items` |
| mailer 有哪些约定和决定？ | `{"type":"project","project_name":"mailer"}` | `project.items` |
| mailer 最近在做什么？ | `{"type":"session","project_name":"mailer","limit":5}` | `session.items` |
| mailer 最近的 Codex 会话有哪些？ | `{"type":"session","project_name":"mailer","harness":"codex","limit":5}` | 同时匹配项目和来源的会话 |
| mailer 在各来源有多少会话？ | `{"type":"session","project_name":"mailer","group_by":"harness"}` | 每个来源的 `session_count` |

**按项目筛选会话需要工作目录绑定。** 新工作区没有绑定，用 `reme manage_agent action=list_projects` 查看现有绑定。同一个 `project_name` 搭配 `type=session` 查关联会话，搭配 `type=project` 查项目概览。

- 传 `{}` 或只传 `limit`、`page` 时，三类结果各自分页。`limit` 每类每页默认 20 条，可设为 1 到 20。`page` 从 1 开始。
- `type=global` 只接受分页参数。`type=project` 还可按 `project_name` 筛选。`harness`、`session_id`、`group_by` 只用于会话，传任意一个都可省略 `type=session`。
- 会话来源、ID 和项目名都按完整值匹配。多个筛选条件取交集。要找笔记中的词句，用 [`search`](./indexes/full_text.md)。

## 从摘要找到完整概览

例如，运行 `reme list_context type=session harness=codex session_id=mail-42`，返回结果中的 `session.items` 可能包含下面这一项。

```json
{
  "description": "已定位重复投递的原因，等待验证修复。",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42",
  "working_directories": ["/work/mailer"],
  "project_names": ["mailer"]
}
```

先读 `description`，确认与当前任务有关，再用 Shell 打开返回的 `origin_path`。例如 `reme shell cmd="cat remefs://auto_memory/codex/mail-42/OVERVIEW.md"`。如果 `origin_path` 为 `null`，可能已有会话活动，但概览还没有摘要。保留会话 ID，稍后再查，避免猜测文件路径。

## 统计和翻页

假设 mailer 有 6 次 Codex 会话和 1 次 Claude Code 会话。按来源分组后，`session.total` 是 2，表示有两个来源。`session.items` 中两行的 `session_count` 分别为 6 和 1。去掉 `group_by` 即可查看会话明细。

```bash
reme list_context type=session project_name=mailer group_by=harness
reme list_context type=session project_name=mailer harness=codex limit=5
reme list_context type=session project_name=mailer harness=codex limit=5 page=2
```

后两次查询的 `session.total` 都是 6，`total_pages` 是 2。第一页的 `range` 为 `[1,5]`，第二页为 `[6,6]`。只有当 `page` 小于该类别的 `total_pages` 才需要继续翻页。

## 如何核实概览里的结论

先从项目概览中找决定，再从会话概览中找依据。`list_context` 不返回聊天正文。核对会话片段时，按概览引用中的 `resource_path` 和 `ranges` 取原文，并将 `generation` 作为 Shell 的 [`expected_generation`](./file_system.md) 传入。若没有权限读取来源，应说明无法核实。

## 按项目筛选时如何配置工作目录

在运行 `default` 服务的工作区中，用 `bind` 把会话日志中的绝对工作目录关联到项目。第一次绑定就会创建映射，重复绑定同一目录不会产生重复记录。绑定只用于判断会话归属，不授予目录访问权限。

项目名会用作目录名，按 UTF-8 编码最多 255 字节。请使用 Windows 也支持的单个名称，避免 `CON`、`NUL.txt`、末尾的空格或句点。ReMe 保留原始拼写，忽略大小写和 Unicode 规范化差异来检查重名。例如，绑定 `Mailer` 后，给同一项目添加目录时也要写 `Mailer`。

```bash
reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'
reme manage_agent action=bind project_name=admin paths='["/work/mailer/admin"]'
reme manage_agent action=list_projects
reme list_context type=session project_name=mailer limit=5
```

`paths` 始终传非空数组，即使只有一个目录。`bind` 追加目录，`replace` 替换已有项目的全部绑定，`unbind` 只移除指定目录。替换前先核对要保留的目录。任一目录无效，整次修改都不会保存。

```bash
reme manage_agent action=list_projects project_name=mailer
reme manage_agent action=replace project_name=mailer paths='["/work/mailer","/work/mailer-review"]'
reme manage_agent action=unbind project_name=mailer paths='["/work/mailer-review"]'
```

映射保存在 `remefs://agents/auto-project/agent.json` 的 `projects` 字段中。修改后，已有会话的查询结果立即更新，`auto-project` 从下一批开始按新映射整理。解绑最后一个目录会移除映射，保留项目笔记和[自定义任务](./context_agent.md#project-task)。工作区权限受限时，只能用 `list_projects` 查看可见项目的绑定。

匹配时优先选择最深的已配置祖先目录。在 `/work/mailer/src` 中的会话归入 `mailer`，在 `/work/mailer/admin/src` 中的会话归入 `admin`。会话查询结果中，工作目录未知时省略 `working_directories`，没有匹配项目时省略 `project_names`。

从所选项目的概览查看构建命令，从全局概览查看回复语言等通用偏好。`project_name` 只对本次 `list_context` 调用生效。要在 mailer 的笔记中查找构建说明，可以运行 `reme search query=build path=remefs://project/mailer`。

项目已列出但没有概览时，检查日志中的工作路径、[采集起点](./connector.md)、Agent 状态和索引刷新。只有手写笔记时，请直接用 `reme search`。
