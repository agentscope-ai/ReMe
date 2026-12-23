# Context Agent

周二，团队验证了复用消息 ID 可以避免重复投递。周三，重启服务后，同一个 ID 又投递了一封邮件。Context Agent 应该如何更新这条记忆？

如果你只想知道自己的助手有没有在整理，先看[助手状态](./manage_agent.md#status)。如果想让它以后把“建议”和“决定”分开写，先读[这个项目的整理规则](./manage_agent.md#task)。下面用一次重启测试，解释它拿到新材料后会做什么。

## 一轮处理如何改变结论

假设两次测试都在 `mailer` 项目绑定的目录里进行。[后台任务](../../reme/steps/context_agent/run.py)会把相关记录交给[项目助手](../../reme/components/context_agent/project.py)。它要做的是弄清楚，为什么同一个测试昨天通过了，今天却失败了。

| 阶段 | 本例中的动作 |
| --- | --- |
| 准备 | 确定目标 `project/mailer/SUMMARY.md`，加载当前项目的任务和可用工具 |
| 阅读 | 读取本批引用的重启测试记录，再查已有摘要和去重测试笔记 |
| 比较 | 核对两次实验的差异，确认周二只验证了同一进程内的重试 |
| 修订 | 摘要保留一次重试的决定，注明跨重启去重失败。主题笔记保留两次测试条件和出处 |
| 确认 | 该读的材料都读完了，模型正常结束，这批材料也仍然有效。助手告诉收件箱“这一批处理完了” |

读完后，下一位 Agent 应能直接回答「什么情况下仍会重复投递」。如果后来只是转述同一份测试报告，也可以保持原有笔记不变。判断由任务和模型完成，运行时负责检查输入、授权和确认条件。具体流程见 [ContextAgent](../../reme/components/context_agent/base.py) 的 `prepare`、`_execute` 和 `_drain`。

## 什么时候可以写记忆？

**先用 [`read_inbox`](../../reme/steps/inbox/read_inbox.py) 看这次要读什么。** ReMe 会核对这批材料是否还有效。对于会话记录，助手先拿到的是一份清单，上面写着去哪里读原文。拿到清单还不算读完。

1. 如果返回 `parts`，先按顺序运行每条 `cmd`，拼接各段文本再解析 JSON。这些[临时分片](../../reme/components/context_agent/parts.py)只在本次运行中可读。直接返回 `items` 时跳过此步。
2. 对会话输入，逐条执行清单中的原文命令。只有命令成功、输出非空且没有截断，才算读完对应文本。图片按任务需要另行查看。直接携带事件正文的消息无需再读会话日志。
3. 本批所有必需文本都读完后，运行时才开放目标目录的写权限。已选 Skill 和来源材料保持只读。工具和存储本身的限制仍然生效。

这解释了为什么只看最后一句回复就尝试写摘要可能失败。具体输入格式见[读取当前任务的输入](#inbox)。

## 失败后从哪一步重试？

[收件箱](../../reme/components/inbox/batch.py)按批记进度。**一批最多试 3 次，第一次也算在内。** 漏读了材料、模型返回 `failed`，或者遇到可以重试的错误，都算在这 3 次里。

如果要重新调用模型，它会拿到同一批材料，但得从头读一遍。如果笔记已经整理好，只是没能告诉收件箱“处理完了”，就只重试这一步。权限不够、任务停用或运行中断时，本次处理就会停止。

此前提交的文件写入可能已经生效。重试应先读当前记录，避免重复追加同一证据。各 Agent 如何分批和唤醒见[消息与调度](./inbox_scheduling.md)。

## 如何判断长期偏好？

内置的 `auto-dream` 只把跨项目仍适用的个人信息写进正式记忆。用户明确要求今后沿用的偏好可以直接记录。从行为推断的偏好需要多个独立场景的证据。一次性要求和项目配置留在会话或项目里。

看起来像个人习惯、但适用范围还不确定时，`auto-dream` 会按需写入 `global/DRAFT.md`，保留场景、出处和疑问。这是普通的可搜索主题笔记，正文、`description` 和 `memory_tags` 都标明“草稿”。每批先核对已有草稿。确认后把结论移入 `SUMMARY.md` 或正式主题，用户否认猜测时只删除对应草稿，不推断相反的偏好。未确认的观察不作为用户要求。

## 工作区文件

内置 Context Agent 在 `remefs://agents/<agent_name>/` 下按需创建文件。继承 `PluginContextAgent` 的 Agent 自动使用 `remefs://agents/plugin/<agent_name>/`，例如 `remefs://agents/plugin/auto-finance/`。`plugin` 是该命名空间的保留名称。启动时，若新的插件收件箱目录不存在，系统会将旧目录迁移到新路径。

| 文件 | 内容 |
| --- | --- |
| `agent.json` | `enabled` 保存启停状态。项目 Agent 还用 `projects` 保存项目与工作目录的映射。缺省时启用，项目映射为空。 |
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

每批从新会话开始。ReMe 只提供配置的系统提示词（含选定 Skill 的名称、说明和路径）、当前任务和获准的工具。材料由 Agent 调用 `read_inbox` 读取。

Codex 不注入项目指令、宿主技能、原生记忆或环境说明。如果配置的 `CODEX_HOME` 有 `AGENTS.md` 或 `AGENTS.override.md`，后台进程使用其下独立的 `reme-context/` 目录。使用 OAuth 时，该目录需要独立登录。Claude Code 使用精简模式，跳过 `CLAUDE.md` 和自动记忆，保留 SDK 的身份与计费标记。AgentScope 关闭运行状态提醒。普通会话沿用自己的配置。

以 `reme-record` 为例，[Skill 目录](../../reme/components/context_agent/catalog.py)提供本次选中的技能信息。模型先看到名称、说明和路径，需要核对写作规则时，再通过 Shell 读取[完整正文](../../reme/builtin/skills/reme-record_zh/SKILL.md)。

## 时间和时区

Agent 使用应用的 `timezone`，默认取系统时区。ReMe 启动 Codex 和 Claude Code 时，用应用时区覆盖子进程的 `TZ`，宿主进程不受影响。显式设置 `timezone: null` 时，Agent 跟随宿主机。如果宿主机只提供偏移量，无法识别区域时区，请指定 IANA 名称，例如 `Asia/Shanghai`。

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

用 `get_task` 可以看到完整的任务模板，里面的占位符还没换成实际内容。每批只使用一份模板。工作区的 `TASK.md` 优先，否则按应用语言加载对应后端的 YAML 文件。例如 `project.yaml` 中的 `task_zh` 是项目整理的中文任务，缺少翻译时使用 `task`。

自定义模板会替换整条用户消息。公共系统提示词已要求调用 `read_inbox`，`TASK.md` 只需写清自己的任务。可用 `{memory_dir}` 引用记忆目录，用 `{path}` 引用其中的 `SUMMARY.md`。会话任务还可用 `{harness}`、`{session_id}`，项目用 `{project_name}`，插件用 `{agent_name}`。JSON 示例和未知占位符原样保留。

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` 替换全文，下次运行时生效。`action=disable` 会停用 Agent 并取消当前运行，`action=enable` 恢复处理，两者都需要 `agent_name`。`action=reset_task` 会删除自定义覆盖并恢复内置任务，先备份再执行。

### 为不同项目设置整理任务 {#project-task}

备份、修改和恢复任务的完整示例见[管理 Context Agent](./manage_agent.md#task)。

查状态或启停整个项目 Agent 时传 `agent_name=auto-project`。修改单个项目的任务时只传 `project_name`，两个名称不能同时传。先[绑定工作目录](./project_memory.md)，再读取任务全文。将修改后的完整内容保存到本机的 `task.md`。

```bash
reme manage_agent action=get_task project_name=mailer
reme manage_agent action=update_task project_name=mailer < task.md
```

同一项目的所有目录共用一份任务。默认使用内置任务，只有 `update_task` 会创建或覆盖 `remefs://agents/auto-project/mailer/TASK.md`，从下一批开始生效。运行 `reme manage_agent action=reset_task project_name=mailer` 可删除这份自定义任务，恢复当前内置版本。其他项目不受影响。

查看 [Context Agent 提示词](https://reme.agentscope.io/zh/prompts)，对照每个 Agent 的 System Prompt、User Query、技能和工具。

## 能调用哪些工具？

AgentScope、Claude Code 和 Codex 按本批权限展示工具说明和参数。所有 Context Agent 共享 [Skill 目录](./skill_config.md)，每个 Agent 只看到自己选用的技能。例如，选择 `reme-record` 后，可在本批的 Shell 中执行 `cat remefs://skills/builtin/reme-record/SKILL.md`。正文随工具结果返回。参见[记忆的四个范围](./memory.md)和 [Skill 参考](https://reme.agentscope.io/zh/prompts/skills)。

- 读完本批全部必需文本后，Shell 和 Python 可以在目标目录内创建、替换、移动和删除普通文件，仍受 Job 和存储权限限制。只有本批也提供 Python 时，Shell 才能执行 `python -c`。会话原文、来源图片和已选 Skill 只读，访问范围限于本批授权。
- 用 [list_frontmatter](./memory_files.md#list-frontmatter) 看同级主题的文件名、描述和标签。用 [update_frontmatter](./memory_files.md#frontmatter) 更新主题的 `description` 和 `memory_tags`。
- [准备批次](../../tests/unit/test_context_tools.py)时，如果 `SUMMARY.md` 不存在，服务会创建空文件。用 `apply_patch` 的 `*** Update File` 写入正文。摘要不加文件头，只能原地编辑。主题文件按需增删改名。
- `auto-dream` 和 `auto-finance` 还可用 `manage_reminder` 查重、提交和[撤销自己待处理的提醒](./reminder.md)。

## 如何读取当前任务的输入？ {#inbox}

Context Agent 用空参数 `{}` 调用 `read_inbox`。按顺序处理返回的 `items`，重复调用仍会读到同一批。工具名以当前会话提供的为准。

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

- **读取原文**。对每个 `item` 调用 `shell`，将 `item["reme_shell"]["cmd"]` 作为 `cmd` 参数。使用该项返回的完整命令，保留行号，不追加管道。
- **查看配图**。用 `images = item.get("reme_view_image", [])` 取出图片列表。例如，比较修改前后的截图时，调用两次 `view_image`，分别传入 `images[0]["path"]` 和 `images[1]["path"]` 作为 `path` 参数。单张图也用数组，无图时省略该字段，跳过看图即可。

**业务消息（`message`）**。每项直接包含业务数据，字段由来源决定。例如，`auto-finance` 收到新闻条目时，读取 `item["title"]` 和 `item["published_at"]` 即可得到标题和发布时间。

当新证据还需要用户采取行动时，继续看[主动感知与提醒](./proactive.md)。
