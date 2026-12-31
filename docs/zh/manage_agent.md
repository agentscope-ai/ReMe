# 管理后台助手

<a id="管理-context-agent"></a>ReMe 用后台助手（Context Agent）把对话整理成会话笔记、项目决定和长期偏好。没看到摘要时，先查助手状态。如果需要长期区分“提出建议”和“确认决定”，可以[修改整理任务](#task)。

## 谁在整理，谁在等？ {#status}

启动[上下文服务](./quick_start_context.md#start)后，在另一个终端查状态。第一条列出全部后台助手，第二条只看会话助手。[Remy](./reminder.md) 接收提醒，由外部助手通过 `reminder_inbox` 处理，不在此列表中。

```bash
reme manage_agent action=list
reme manage_agent action=list agent_name=auto_memory
```

```json
[{"agent_name":"auto_memory","enabled":true,"running":false,"has_pending":false}]
```

上面的 `auto_memory` 已启用，当前空闲，没有积压。排查时，先从完整列表确认名称，再按状态继续。

| 看到什么 | 下一步 |
| --- | --- |
| `enabled=false` | 需要继续整理时[重新启用](#pause)，再用新对话验证 |
| `running=true` | 等当前批次结束，再[查摘要](./context.md) |
| `has_pending=true`，但没在运行 | 先对照[同一目录的消息数量和等待时间](./inbox_scheduling.md#check)。已到条件时，查服务日志和[重试规则](./context_agent.md#retry) |
| 没有积压，也没有新摘要 | 检查[采集进度](./connector.md)。`auto_project` 还需要[绑定项目目录](./project_memory.md#bind)。任务也可能判断无需更新笔记 |

## 暂停和恢复 {#pause}

比如你想暂停全局偏好的整理，同时继续记会话。执行前先看 `running`，**停用会取消当前运行**。

```bash
reme manage_agent action=disable agent_name=auto_dream
reme manage_agent action=list agent_name=auto_dream
```

暂停期间，这个助手不再接收新输入。采集器和其他助手仍会工作，已有笔记也还在。要停止读取会话，应该停止服务或调整[采集范围](./connector.md)。恢复时用下面的命令，别指望它自动补齐停用期间的对话。

```bash
reme manage_agent action=enable agent_name=auto_dream
```

通过 `reme health_check --json` 检查工作进程是否就绪。如果积压长期不变，查看服务日志。

启停 `auto_project` 会影响所有项目。只想改一个项目的整理方式，保持助手开启，按下面的步骤操作。

## 只改 mailer 的整理规则 {#task}

用 `manage_agent` 和 `agent_name` 管理助手状态和开关。用 `manage_project` 和 `project_name` 管理[目录绑定](./project_memory.md#bind)和项目模板。

先确认当前服务能看到 `mailer` 绑定的目录。仅写入项目摘要不会建立目录绑定。

```bash
reme manage_project action=list project_name=mailer
```

如果列表为空，先[绑定项目目录](./project_memory.md#bind)，或选择你有权访问的已绑定项目，再读取任务模板。

```bash
reme manage_project action=get_task project_name=mailer
```

看返回的 `source`。`default` 表示正在用内置规则，`workspace` 表示已经有人改过。`task` 是完整模板，执行时才会填入 `{project_name}`、记忆目录 `{memory_dir}` 和摘要路径 `{path}`。保留这些占位符。

**先备份，再编辑。** 下面会把完整回执保存到临时目录的 `backup.json`，打印原来的 `source`，并把正文另存为 `original.md` 和供编辑的 `task.md`。如果没有打印文件路径，先检查报错。后续步骤请留在同一终端。需要长期保留时，请把备份另存到安全的位置。

```bash
dir=$(mktemp -d) &&
reme manage_project action=get_task project_name=mailer --json > "$dir/backup.json" &&
python -c 'import json, sys
saved = json.load(sys.stdin)["answer"]
print(saved["source"], file=sys.stderr)
sys.stdout.write(saved["task"])' < "$dir/backup.json" > "$dir/original.md" &&
cp "$dir/original.md" "$dir/task.md" &&
echo "$dir/task.md"
```

打开最后打印的文件，确认有原来的内容，再在末尾加一条规则。例如，“把提议和已确认的决定分开。写下重试次数时，附上确认依据和还没验证的情况。”

**`update_task` 替换全文。** 保存文件后提交，再读回来，确认 `source` 是 `workspace` 且原规则还在。

```bash
reme manage_project action=update_task project_name=mailer < "$dir/task.md"
reme manage_project action=get_task project_name=mailer
```

下一批整理时，`mailer` 的所有绑定目录共用这份规则。它保存在 `remefs://agents/auto_project/mailer/TASK.md`。等有了新对话，再查 `reme list_context type=project project_name=mailer`，核对提议有没有单独列出。改规则不会立即重写旧笔记。

## 怎么撤回这次修改？

根据修改前的 `source` **二选一**。原先是 `workspace` 时，用备份恢复上一次的自定义内容。

```bash
reme manage_project action=update_task project_name=mailer < "$dir/original.md"
```

原先是 `default` 时，删除自定义任务，重新使用当前内置规则。`reset_task` 不保留修改历史。

```bash
reme manage_project action=reset_task project_name=mailer
```

会话或全局模板由 `reme manage_agent action=get_task agent_name=auto_memory` 管理，也可指定 `agent_name=auto_dream`。受限工作区只能通过 `manage_project action=list` 查看有权限的项目绑定。两个 Job 可以分别决定是否对外公开。

整理任务决定要记什么。要调整助手能查阅的操作说明，见 [Skill 配置](./skill_config.md)。要核对工具权限，见 [Context Agent](./context_agent.md)。参数和行为分别见[命令定义](../../reme/plugins/context/steps/manage_agent.py)和[任务读写代码](../../reme/plugins/context/components/agent/context.py)。
