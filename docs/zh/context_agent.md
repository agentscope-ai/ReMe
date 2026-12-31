# Context Agent

周二复用消息 ID 能避免重复投递。周三重启后，同一个 ID 又投递了一封邮件。Context Agent 要做的，是把旧结论的适用条件写清楚。查运行状态或调整规则，见[管理后台助手](./manage_agent.md)。

## 一轮处理如何改变结论

假设两次测试都在 `mailer` 的绑定目录中进行。[后台任务](../../reme/plugins/context/steps/run.py)把这一批记录交给[项目助手](../../reme/plugins/context/components/agent/project.py)。

| 阶段 | 本例中的动作 |
| --- | --- |
| 准备 | 确定目标 `project/mailer/SUMMARY.md`，加载项目任务和收件箱选中的轮次 |
| 阅读 | 读取本批引用的重启测试记录，再查已有摘要和去重测试笔记 |
| 比较 | 核对两次实验的差异，确认周二只验证了同一进程内的重试 |
| 修订 | 摘要保留一次重试的决定，注明跨重启去重失败。主题笔记保留两次测试条件和出处 |
| 确认 | 模型返回 `completed`，授权和输入校验通过后，收件箱将整批标为已处理 |

任务和模型决定要不要改笔记。若只是转述旧报告，可以保持原样。[运行时](../../reme/plugins/context/components/agent/run.py)负责核对输入、权限和确认条件。

## 模型每批会看到什么？ {#project-task}

[准备本批输入](../../reme/plugins/context/components/agent/context.py)时，助手先确定摘要路径和本批材料，再渲染任务。用[提示词浏览器](https://reme.agentscope.io/zh/prompts)对照下面三处。

| 位置 | 内容 | 何时确定 |
| --- | --- | --- |
| 系统提示词 | 助手角色、共用要求 | 启动时创建[独立 Wrapper](./agent_wrapper.md#isolation) |
| 用户消息 | 填入当前目录、摘要路径等值的任务全文 | 每批选择模板 |
| `read_inbox` 工具说明 | 选中的 Skill 名称、说明和路径 | 本批与重试共用[同一份文件](./skill_config.md)。按需读取正文 |

`get_task` 返回尚未替换占位符的完整模板。每批只选一份。工作区 `TASK.md`（`source=workspace`）优先，否则按应用语言读取后端 YAML 的 `task_zh` 或默认的 `task`（`source=default`）。

自定义任务替换整条用户消息。公共系统提示词已要求读取收件箱，任务只需说明要记录什么。占位符 `{memory_dir}` 和 `{path}` 分别表示目录和摘要路径。会话还可用 `{harness}`、`{session_id}`，项目用 `{project_name}`，插件用 `{agent_name}`。未知占位符和 JSON 保留原样。

项目的所有绑定目录共用一份任务。[备份、修改或恢复模板](./manage_agent.md#task)后，从下一批生效。

### 时间和时区

`timezone` 默认为 `Asia/Shanghai`。可设为其他 IANA 时区名，或设为 `null` 跟随宿主机。该设置影响助手运行环境。定时计划有独立的 `timezone`，默认 UTC。

ReMe 不在系统指令或任务中写入当前时间。需要精确时间时，调用 [Shell](./shell.md) 的 `date +%FT%T%z`。记录历史事件时，以来源时间为准。

## 能调用哪些工具？

AgentScope、Claude Code 和 Codex 使用助手预先配置的工具。`job_tools` 决定助手能直接调用哪些 Job，收件箱和提醒等工具仍按各自的规则授权。

- [Shell](./shell.md) 和 [Python](./python.md) 默认可以跨会话、跨项目查阅材料。实际可用的命令和路径由 Job 配置、`allowed_paths` 和存储权限决定。本次调用提供的 Skill 和长行分片是临时只读文件。
- 从 `job_tools` 移除 `python` 只会隐藏独立工具。如果 Shell 允许该命令，同一文件系统上的 Python Job 也已启用，仍能通过 Shell 运行 `python -c`。要关闭这条入口，请[限制 Shell 可用命令](./configuration.md#commands)或禁用 Python Job。
- `list_frontmatter` 查看主题描述和标签，`update_frontmatter` 更新 `description` 和 `memory_tags`。
- [准备批次](../../tests/unit/test_context_tools.py)时缺失的 `SUMMARY.md` 会自动创建。用 `apply_patch` 的 `*** Update File` 原地修改纯正文，避免删除或改名。
- `auto_dream` 和 `auto-finance` 还可[管理提醒](./reminder.md#roles)。

在调用模型前，助手先检查 Shell 能否读取本批分片和原文件。缺少权限时，本批保留在[收件箱](./inbox_scheduling.md)。

## 如何读取当前任务的输入？ {#inbox}

Context Agent 用空参数 `{}` 调用 [`read_inbox`](../../reme/plugins/context/steps/read_inbox.py)，按顺序处理返回的 `items`。若返回 `parts`，依次执行每条 `cmd`，拼接[分片](../../reme/plugins/context/components/agent/parts.py)后再解析 JSON。重复调用仍会读到同一批。

**会话记录（`harness`）**。`auto_memory`、`auto_dream` 和 `auto_project` 收到每段原文的建议读取命令。一轮对话可能拆成多项。下面节选了一项带两张配图的返回结果。

```json
{
  "items": [
    {
      "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc/messages.jsonl"},
      "reme_view_image": [
        {"path": "remefs://resource/codex/abc/images/before.png"},
        {"path": "remefs://resource/codex/abc/images/after.png"}
      ]
    }
  ]
}
```

- **读取原文**。从 `item["reme_shell"]["cmd"]` 开始。上下文不足时，可在允许的命令范围内调整 `sed` 行号、用 `grep` 搜索或用管道筛选结果。例如，上例的 `1,2p` 可以改成 `1,10p`，查看后续讨论。
- **引用原文**。引用本批条目时，原样保留 `resource_path`、`generation`、`turn_id` 和 `ranges`。扩大阅读范围后，引用仍指向原来的行。
- **拼接长行**。分片是本次尝试的临时只读文件。依次执行给出的 `cat` 命令，按顺序拼接输出。
- **查看配图**。用 `images = item.get("reme_view_image", [])` 取出图片列表。例如，比较修改前后的截图时，调用两次 `view_image`，分别传入 `images[0]["path"]` 和 `images[1]["path"]` 作为 `path` 参数。单张图也用数组，无图时省略该字段，跳过看图即可。

`reme_view_image` 列出本批相关的配图。助手也可用 `view_image` 查看文件权限允许的其他图片。Context 不核对图片版本。若配图过期、已更换或无法读取，可以继续整理文字，引用时只描述能够核实的内容。

**业务消息（`message`）**。每项直接包含业务数据，字段由来源决定。例如，`auto-finance` 收到新闻条目时，读取 `item["title"]` 和 `item["published_at"]` 即可得到标题和发布时间。

`auto-finance` 尽量把同一次采样的行情放在一批。超过条数或字节限制时，优先按品种分组。本批没有某项行情时，保留它原来的结论和采样时间。

## 写文件与确认收件箱是两个步骤 {#ack}

助手调用文件工具时，与直接调用同一个 Job 遵守相同的[文件权限](./runtime.md#reader)。提示词指定笔记目录，要求保留原文、准确引用并原地更新 `SUMMARY.md`。Context 不额外限制写入目录或保护摘要。需要强制限制读写范围时，请配置文件系统权限。

[提示词](../../reme/plugins/context/steps/read_inbox.yaml)要求助手用 [`read_inbox`](#inbox) 读完本批材料。运行时不逐条检查阅读进度。未调用 `read_inbox`、漏读或输出截断都不会单独阻止写笔记、变更提醒或确认批次，也不会触发模型重试。**整批确认后，漏读的内容不会自动补发。**

文件工具读取当前内容。文件改动后，ReMeFS 按现有规则[更新索引或使索引失效](./indexes/overview.md)。

**确认批次就是把这批消息标记为已处理。** 例如，助手开始时收到 3 条消息，期间又来了第 4 条。模型返回 `completed` 后，收件箱只将前 3 条移出待办。第 4 条留到下次处理，补读其他材料也不会扩大本批范围。

对于会话记录，Context 在变更提醒或确认批次前，会复核所选的会话版本和轮次。若原文已变更或过期，本批不会确认，已完成的文件改动也不会回滚。

<a id="retry"></a>

## 失败后从哪一步重试？

[模型执行和收件箱确认](../../reme/plugins/context/components/agent/context.py)共用最多 **3 次尝试**，含首次调用。

- 模型返回 `failed` 或遇到可重试的异常时，下一次重新处理同一批材料。先核对已写入的笔记，避免重复追加。
- 如果最后一次模型调用仍返回失败或抛出异常，该目录会保留当前批次及后续轮次。已选中的其他目录可以继续处理，整次运行仍报告失败。
- AgentScope 的最后一次模型调用因 `content_filter` 结束时，即使已返回部分文字，这批输入也会保留待处理。正常完成时即使没有写笔记也可以确认。
- 模型已成功，只有收件箱确认失败时，剩余次数只重试确认。
- 权限不足、任务停用或运行中断时，本次处理停止。已提交的写入可能保留。

## 工作区文件

每个 [Agent](../../reme/plugins/context/components/agent/base.py) 创建自己的收件箱。内置和插件助手统一把运行状态保存在 `remefs://agents/<agent_name>/`。例如，`auto-finance` 在 `remefs://agents/auto-finance/` 跟踪待处理消息，在 `remefs://plugin/auto-finance/` 写记忆。下面列出后台助手的状态文件。

| 文件 | 内容 |
| --- | --- |
| `agent.json` | `enabled` 保存启停状态。项目 Agent 还用 `projects` 保存项目与工作目录的映射。缺省时启用，项目映射为空。启动和写入时都会校验字段名和类型。 |
| `inbox.json` | 收件箱在这里记下哪些材料还在排队，哪些已经处理完。 |
| `TASK.md` | 自定义任务。项目 Agent 按项目保存到 `<project_name>/TASK.md`。没有自定义任务时使用内置任务。 |

例如，以下 `auto_project/agent.json` 将两个工作目录绑定到同一个项目。切换开关会保留这些绑定。

```json
{
  "enabled": true,
  "projects": {"mailer": ["/work/mailer", "/work/mailer-review"]}
}
```

解绑最后一个工作目录时，如果项目笔记目录或自定义任务仍在，`projects` 会用空数组保留原项目名。该项目不会出现在绑定列表中，重新绑定时请使用原名。

当新证据还需要用户采取行动时，继续看[主动感知与提醒](./proactive.md)。
