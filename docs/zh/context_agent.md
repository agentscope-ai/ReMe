# Context Agent 如何完成一轮任务

以 `auto_memory` 为例。Connector 的新消息进入收件箱后，Agent 领取同一会话的待处理内容，加载任务和 Skill，在允许的路径内阅读材料、更新笔记，成功后确认批次。中断时，之前的文件写入可能仍然有效。任务应先读已有记录再更新。

## 哪个任务会处理这条消息？

| 内置任务 | 如何选择材料 | 什么时候执行 |
| --- | --- | --- |
| `auto_memory` | 按 Harness 和会话 ID 分组 | 新批次可唤醒，也会定期检查 |
| `auto-project` | 按来源工作目录分组，匹配已配置的项目 | 新批次可唤醒，也会定期检查 |
| `auto-dream` | 检查能够支持长期偏好的材料 | 默认每五分钟检查一次 |

每次尝试都要成功调用 `reme_read_inbox()`。模型返回 `completed` 且本批仍有效时，ReMe 才确认消费。读完后可以决定不写笔记。查看[已整理的概览](./context.md)可核对结果。

一次调度最多尝试 3 次（含首次）。漏读、模型返回 `failed` 和调用异常共用这个上限。每次重试使用新会话，读取同一批输入。若只剩消费确认失败，剩余次数只重试确认。等待输入、中断、停用或权限不足时停止。未确认的消息留给下次调度。

## 工作区文件

每个 Context Agent 在 `remefs://agents/<agent_name>/` 下按需创建文件。

| 文件 | 内容 |
| --- | --- |
| `agent.json` | `enabled` 保存启停状态。项目 Agent 还用 `projects` 保存项目与工作目录的映射。缺省时启用，项目映射为空。 |
| `inbox.json` | 待处理的输入和消费进度，由收件箱维护。 |
| `TASK.md` | 自定义任务。项目 Agent 按项目保存到 `<project_name>/TASK.md`。没有自定义任务时使用内置任务。 |

例如，以下 `auto-project/agent.json` 将两个工作目录绑定到同一个项目。切换开关会保留这些绑定。

```json
{
  "enabled": true,
  "projects": {"mailer": ["/work/mailer", "/work/mailer-review"]}
}
```

解绑最后一个工作目录时，如果项目笔记目录或自定义任务仍在，`projects` 会用空数组保留原项目名。该项目不会出现在绑定列表中，重新绑定时请使用原名。

## 时间和时区

Agent 使用应用的 `timezone`，默认取系统时区。AgentScope 保留原生时间提示。ReMe 启动 Codex 和 Claude Code 时，用应用时区覆盖子进程的 `TZ`，宿主进程不受影响。显式设置 `timezone: null` 时，Agent 跟随宿主机。如果宿主机只提供偏移量，无法识别区域时区，请指定 IANA 名称，例如 `Asia/Shanghai`。

ReMe 不在系统指令或任务中写入当前时间。需要精确时间时，调用 [Shell](./shell.md) 的 `date +%FT%T%z`。记录历史事件时，以来源时间为准。

## 查看生效的任务

`manage_agent` 默认执行 `list`，列出当前应用加载的 Context Agent，包括插件提供的和已停用的 Agent。传 `agent_name` 可查看单个 Agent。工作区权限受限时，只能用 `list_projects` 查看有权访问的项目绑定。其余操作均需完整工作区权限。

在 `manage_agent_step` 中设置 `agent_names` 可限制可管理的 Agent，空列表表示这个工具无权管理任何 Agent。管理项目时也会检查 `auto-project` 是否在名单中。用 `service.jobs` 控制整个工具对客户端的可见性。

```bash
reme manage_agent action=list
reme manage_agent action=list agent_name=auto-project
reme manage_agent action=get_task agent_name=auto_memory
```

`list` 中的 `running` 表示正在运行，`has_pending` 表示有待处理输入。`get_task` 返回的 `source` 为 `workspace` 时，工作区任务会覆盖内置任务（`default`）。要试验新任务，先在独立工作区保存完整的原任务，再编辑本机的 `task.md`。

`get_task` 返回渲染前的完整模板。每批只使用一份模板。工作区的 `TASK.md` 优先，否则按应用语言加载对应后端的 YAML 文件。例如 `project.yaml` 中的 `task_zh` 是项目整理的中文任务，缺少翻译时使用 `task`。

自定义模板会替换整条用户消息。保留调用 `reme_read_inbox()` 的要求和需要的规则。运行时只替换 `{path}`（目标 `OVERVIEW.md` 路径）和 `{current_time}`（带时区偏移的 ISO 8601 时间）。内置 Agent 使用应用时区。JSON 示例可直接书写，其他占位符原样保留。

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` 替换全文，下次运行时生效。`action=disable` 会停用 Agent 并取消当前运行，`action=enable` 恢复处理，两者都需要 `agent_name`。`action=reset_task` 会删除自定义覆盖并恢复内置任务，先备份再执行。

### 为不同项目设置整理任务 {#project-task}

查状态或启停整个项目 Agent 时传 `agent_name=auto-project`。修改单个项目的任务时只传 `project_name`，两个名称不能同时传。先[绑定工作目录](./context.md)，再读取任务全文。将修改后的完整内容保存到本机的 `task.md`。

```bash
reme manage_agent action=get_task project_name=mailer
reme manage_agent action=update_task project_name=mailer < task.md
```

同一项目的所有目录共用一份任务。默认使用内置任务，只有 `update_task` 会创建或覆盖 `remefs://agents/auto-project/mailer/TASK.md`，从下一批开始生效。运行 `reme manage_agent action=reset_task project_name=mailer` 可删除这份自定义任务，恢复当前内置版本。其他项目不受影响。

查看 [Context Agent 提示词](./prompts.md)，对照每个 Agent 的 System Prompt、User Query、技能和工具。

## 能调用哪些工具？

AgentScope、Claude Code 和 Codex 按本批权限展示工具说明和参数。Context Agent 只加载配置的专用 Skill，不自动加载通用 `reme` 教程。参见[记忆的三个范围](./memory.md)和 [Skill 参考](./reference/skills.md)。

- Shell 和 Python 即使在没有 `apply_patch` 的任务中也只读。Shell 不能启动 Python。会话原文和图片仅按本批授权读取。
- 用 [`list_notes`](./file_system.md#list-notes) 查看 `OVERVIEW.md` 同目录下的笔记名称和摘要，再读相关详情，避免重复建档。
- 先调用私有 `read_inbox`，再在本批目标目录内写入。用 `apply_patch` 修改 Markdown 正文，新增、移动或删除详情。移动时保留文件头，目标不能已存在。`OVERVIEW.md` 由系统创建，禁止覆盖、移动或删除。
- 用 [`update_frontmatter`](./file_system.md#frontmatter) 逐个写入自定义字段，保留概览的身份和来源字段。提醒发送方可以提交提醒、查询自己的记录，并[撤销自己的待处理提醒](./reminder.md)。已送达的通知无法收回。

## 如何读取当前任务的输入？ {#inbox}

Context Agent 用空参数 `{}` 调用 `reme_read_inbox`。按顺序处理返回的 `items`，重复调用仍会读到同一批。

**会话记录（`harness`）**。`auto_memory`、`auto-dream` 和 `auto-project` 收到每段原文的读取命令。一轮对话可能拆成多项。下面节选了一项带两张配图的返回结果。

```json
{
  "items": [
    {
      "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"},
      "reme_view_image": [
        {"path": "remefs://resource/images/before.png"},
        {"path": "remefs://resource/images/after.png"}
      ]
    }
  ]
}
```

- **读取原文**。对每个 `item` 调用 `reme_shell(cmd=item["reme_shell"]["cmd"])`。使用该项返回的完整命令，保留行号，不追加管道。
- **查看配图**。用 `images = item.get("reme_view_image", [])` 取出图片列表。例如，比较修改前后的截图时，分别调用 `reme_view_image(path=images[0]["path"], detail="high")` 和 `reme_view_image(path=images[1]["path"], detail="high")`。单张图也用数组，无图时省略该字段，跳过看图即可。

**业务消息（`message`）**。每项直接包含业务数据，字段由来源决定。例如，`auto-finance` 收到新闻条目时，读取 `item["title"]` 和 `item["published_at"]` 即可得到标题和发布时间。
