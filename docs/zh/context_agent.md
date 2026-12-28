# Context Agent

周二复用消息 ID 能避免重复投递。周三重启后，同一个 ID 又投递了一封邮件。Context Agent 要做的，是把旧结论的适用条件写清楚。查运行状态或调整规则，见[管理后台助手](./manage_agent.md)。

## 一轮处理如何改变结论

假设两次测试都在 `mailer` 的绑定目录中进行。[后台任务](../../reme/plugins/context_agent/steps/run.py)把这一批记录交给[项目助手](../../reme/plugins/auto_project/components/agent.py)。

| 阶段 | 本例中的动作 |
| --- | --- |
| 准备 | 确定目标 `project/mailer/SUMMARY.md`，加载当前项目的任务和可用工具 |
| 阅读 | 读取本批引用的重启测试记录，再查已有摘要和去重测试笔记 |
| 比较 | 核对两次实验的差异，确认周二只验证了同一进程内的重试 |
| 修订 | 摘要保留一次重试的决定，注明跨重启去重失败。主题笔记保留两次测试条件和出处 |
| 确认 | 该读的材料都读完了，模型正常结束，这批材料也仍然有效。助手告诉收件箱“这一批处理完了” |

任务和模型决定要不要改笔记。若只是转述旧报告，可以保持原样。[运行时](../../reme/plugins/context_agent/components/agent/run.py)负责核对输入、权限和确认条件。

## 什么时候可以写记忆？

调用 [`read_inbox`](../../reme/plugins/context_agent/steps/read_inbox.py) 后，运行时会检查输入是否仍然有效。会话输入先返回原文位置，拿到清单后还要把原文读完。

1. 若返回 `parts`，按顺序执行每个 `cmd`，拼接[分片](../../reme/plugins/context_agent/components/agent/parts.py)再解析 JSON。直接返回 `items` 时跳过这一步。
2. 逐条执行[清单](#inbox)中的原文命令。每条都须成功、输出非空且未截断。直接携带事件正文的消息无需回读会话。
3. 本批必需文本全部读完后，才可写目标目录。来源和 Skill 始终只读。

按引用读取时，Shell 只读本次核验通过的那份原文。写笔记、变更提醒和确认批次时，ReMe 都会单独复核所选轮次及其来源。若原文在笔记写入后、确认前发生变化，已写的笔记会保留，本次不再确认或重写。追加新轮次不影响已选轮次，新轮次留到下一次处理。

同批多个轮次来自同一会话时，收件箱只读取一次该会话的副本。多个会话合起来超过读取预算时，收件箱会分批交付。首批确认后，收件箱只标记本组最后一项。重启后即使剩余项低于数量门槛也会继续处理，新到的消息另行判断。单个会话超出读取限额或分片清单过长时，保留这个会话的待处理轮次，继续处理其他会话。

<a id="retry"></a>

## 失败后从哪一步重试？

[模型执行和收件箱确认](../../reme/plugins/context_agent/components/agent/base.py)共用最多 **3 次尝试**，含首次调用。

- 漏读、模型返回 `failed` 或遇到可重试的异常时，下一次从头读取同一批材料。先核对已写入的笔记，避免重复追加。
- 如果最后一次尝试仍然失败、模型抛错或材料未读完，该目录会保留当前批次及后续轮次。已选中的其他目录可以继续处理，整次运行仍报告失败。取消、停用和权限错误会停止本次运行。
- AgentScope 的最后一次模型调用因 `content_filter` 结束时，即使已返回部分文字，这批输入也会保留待处理。正常完成时即使没有写笔记也可以确认。
- 模型已成功，只有收件箱确认失败时，剩余次数只重试确认。
- 权限不足、任务停用或运行中断时，本次处理停止。已提交的写入可能保留。

## 如何判断长期偏好？

`auto-dream` 可以直接记录用户明确要求跨项目沿用的偏好。推断出的习惯要有多个独立场景支持。单次要求和项目配置留在会话或项目中。

未确认的观察可写入 `global/DRAFT.md`，在正文、描述和标签中注明草稿。草稿可搜索。确认后移入摘要或主题，用户否认时只删对应猜测，不推断相反偏好。

## 工作区文件

内置 Context Agent 在 `remefs://agents/<agent_name>/` 下按需创建文件。继承 `PluginContextAgent` 的 Agent 自动使用 `remefs://agents/plugin/<agent_name>/`，例如 `remefs://agents/plugin/auto-finance/`。`plugin` 是该命名空间的保留名称。

| 文件 | 内容 |
| --- | --- |
| `agent.json` | `enabled` 保存启停状态。项目 Agent 还用 `projects` 保存项目与工作目录的映射。缺省时启用，项目映射为空。启动和写入时都会校验字段名和类型。 |
| `inbox.json` | 收件箱在这里记下哪些材料还在排队，哪些已经处理完。 |
| `TASK.md` | 自定义任务。项目 Agent 按项目保存到 `<project_name>/TASK.md`。没有自定义任务时使用内置任务。 |

例如，以下 `auto-project/agent.json` 将两个工作目录绑定到同一个项目。切换开关会保留这些绑定。

```json
{
  "enabled": true,
  "projects": {"mailer": ["/work/mailer", "/work/mailer-review"]}
}
```

解绑最后一个工作目录时，如果项目笔记目录或自定义任务仍在，`projects` 会用空数组保留原项目名。该项目不会出现在绑定列表中，重新绑定时请使用原名。

## 后台任务的输入

后台批次使用一次性会话，只提供系统提示词、当前任务和获准的工具。Codex、AgentScope 和 Claude Code 不为这次调用保存可恢复的会话记录。显式创建的用户会话仍可继续。选用的 [Skill](https://reme.agentscope.io/zh/prompts/skills) 先展示名称、说明和路径，需要时才用 Shell 读取正文。

Codex 不注入项目指令、宿主技能、原生记忆或环境说明。如果配置的 `CODEX_HOME` 有 `AGENTS.md` 或 `AGENTS.override.md`，后台进程使用其下独立的 `reme-context/` 目录。使用 OAuth 时，该目录需要独立登录。Claude Code 使用精简模式，跳过 `CLAUDE.md` 和自动记忆，保留 SDK 的身份与计费标记。AgentScope 关闭运行状态提醒。普通会话沿用自己的配置。

## 时间和时区

`timezone` 默认为 `Asia/Shanghai`。可设为其他 IANA 时区名，或设为 `null` 跟随宿主机。该设置影响助手运行环境。定时计划有独立的 `timezone`，默认 UTC。

ReMe 不在系统指令或任务中写入当前时间。需要精确时间时，调用 [Shell](./shell.md) 的 `date +%FT%T%z`。记录历史事件时，以来源时间为准。

## 查看生效的任务

`get_task` 返回尚未替换占位符的完整模板。每批只选一份。工作区 `TASK.md`（`source=workspace`）优先，否则按应用语言读取后端 YAML 的 `task_zh` 或默认的 `task`（`source=default`）。

自定义任务替换整条用户消息。公共系统提示词已要求读取收件箱，任务只需说明要记录什么。占位符 `{memory_dir}` 和 `{path}` 分别表示目录和摘要路径。会话还可用 `{harness}`、`{session_id}`，项目用 `{project_name}`，插件用 `{agent_name}`。未知占位符和 JSON 保留原样。

[助手管理 Step](../../reme/plugins/context_agent/steps/manage.py) 按 `settings.agent_names` 筛选，空列表表示全部禁止管理。工作区访问受限时只能[查询项目绑定](../../reme/plugins/auto_project/steps/manage.py)，结果按可读目录过滤。

### 为不同项目设置整理任务 {#project-task}

启停整个项目助手用 `agent_name=auto-project`，调整单个项目的任务只传 `project_name`。同一项目所有绑定目录共用一份 `TASK.md`，从下一批生效。操作见[备份、修改和恢复任务](./manage_agent.md#task)。

查看 [Context Agent 提示词](https://reme.agentscope.io/zh/prompts)，对照每个 Agent 的 任务模板、系统提示词、技能和工具。

## 能调用哪些工具？

AgentScope、Claude Code 和 Codex 根据本批授权展示工具和参数。

- Shell 和 Python 在目标目录内操作普通文件，受 Job 和存储权限限制。从 `job_tools` 移除 `python` 只会隐藏独立工具。如果 Shell 允许该命令，同一文件系统上的 Python Job 也已启用，仍能通过 Shell 运行 `python -c`。要关闭这条入口，请[限制 Shell 可用命令](./configuration.md#commands)或禁用 Python Job。
- `list_frontmatter` 查看主题描述和标签，`update_frontmatter` 更新 `description` 和 `memory_tags`。
- [准备批次](../../tests/unit/test_context_tools.py)时缺失的 `SUMMARY.md` 会自动创建。用 `apply_patch` 的 `*** Update File` 原地修改纯正文，避免删除或改名。
- `auto-dream` 和 `auto-finance` 还可[管理提醒](./reminder.md#roles)。

## 如何读取当前任务的输入？ {#inbox}

Context Agent 用空参数 `{}` 调用 `read_inbox`。按顺序处理返回的 `items`，重复调用仍会读到同一批。工具名以当前会话提供的为准。

**会话记录（`harness`）**。`auto_memory`、`auto-dream` 和 `auto-project` 收到每段原文的读取命令。一轮对话可能拆成多项。下面节选了一项带两张配图的返回结果。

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

- **读取原文**。对每个 `item` 调用 `shell`，将 `item["reme_shell"]["cmd"]` 作为 `cmd` 参数。使用该项返回的完整命令，保留行号，不追加管道。单行过长时，多个条目引用同一行。按返回顺序拼接输出。分片命令只在本次尝试中有效。
- **查看配图**。用 `images = item.get("reme_view_image", [])` 取出图片列表。例如，比较修改前后的截图时，调用两次 `view_image`，分别传入 `images[0]["path"]` 和 `images[1]["path"]` 作为 `path` 参数。单张图也用数组，无图时省略该字段，跳过看图即可。

配图按需查看。每次调用 `view_image` 时，ReMe 都会用采集时记录的 SHA-256 核对图片内容，再解码同一份数据。要看的图片已删除、内容改变或无法解码时，本批次不能继续写笔记或确认输入。每次写入前和最终确认前，ReMe 都会重新核对已查看的图片。用相同内容覆盖文件仍可继续。

**业务消息（`message`）**。每项直接包含业务数据，字段由来源决定。例如，`auto-finance` 收到新闻条目时，读取 `item["title"]` 和 `item["published_at"]` 即可得到标题和发布时间。

`auto-finance` 尽量把同一次采样的行情放在一批。超过条数或字节限制时，优先按品种分组。本批没有某项行情时，保留它原来的结论和采样时间。

当新证据还需要用户采取行动时，继续看[主动感知与提醒](./proactive.md)。
