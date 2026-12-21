# Context Agent 如何完成一轮任务

以 `auto_memory` 为例。Connector 的新消息进入收件箱后，Agent 领取同一会话的待处理内容，加载任务和 Skill，在允许的路径内阅读材料、更新笔记，成功后确认批次。中断时，之前的文件写入可能仍然有效。任务应先读已有记录再更新。

## 哪个任务会处理这条消息？

| 内置任务 | 如何选择材料 | 什么时候执行 |
| --- | --- | --- |
| `auto_memory` | 按 Harness 和会话 ID 分组 | 新批次可唤醒，也会定期检查 |
| `auto-project` | 按来源工作目录分组，匹配已配置的项目 | 新批次可唤醒，也会定期检查 |
| `auto-dream` | 检查能够支持长期偏好的材料 | 默认每五分钟检查一次 |

模型返回 `completed`，且本批次仍然有效时，ReMe 才确认这批引用。一次确认只推进当前任务的处理进度。即使没有需要写入的变化，任务也可以完成。要确认结果，查看[已整理的概览](./context.md)，再核对文件中的来源。

## 时间和时区

Agent 使用应用的 `timezone`，默认取系统时区。AgentScope 保留原生时间提示。ReMe 启动 Codex 和 Claude Code 时，用应用时区覆盖子进程的 `TZ`，宿主进程不受影响。显式设置 `timezone: null` 时，Agent 跟随宿主机。如果宿主机只提供偏移量，无法识别区域时区，请指定 IANA 名称，例如 `Asia/Shanghai`。

ReMe 不在系统指令或任务中写入当前时间。需要精确时间时，按内置 `reme` Skill 的说明调用 [Shell](./shell.md) 的 `date`。记录历史事件时，以来源时间为准。

## 查看生效的任务

`manage_agent` 需要完整工作区权限。默认管理当前应用加载的所有 Context Agent，包括插件提供的和已暂停的 Agent。`action=list` 可用 `agent_name` 筛选。若在 `manage_agent_step` 上显式配置 `agent_names`，则只能查看和管理名单中的 Agent。空列表不允许管理任何 Agent。如需限制客户端访问，请通过 `service.jobs` 控制整个管理 Job 的可见性。

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto_memory
```

检查任务来源及积压。工作区的任务覆盖内置默认值。要试验新任务，先在独立工作区保存完整的原任务，再编辑本机的 `task.md`。

```bash
reme manage_agent action=update_task agent_name=auto_memory < task.md
reme manage_agent action=get_task agent_name=auto_memory
```

`update_task` 替换全文。需要暂停采集后的整理时用 `action=disable`，恢复用 `action=enable`，均需传 `agent_name`。`action=reset_task` 会删除自定义覆盖并恢复内置任务，先备份再执行。

## 能调用哪些工具？

内置任务通过私有 `read_inbox` 读取本批次的来源引用。允许调用的工具、Skill 和目录由配置与运行时共同限定。参见[记忆的三个范围](./memory.md)和 [Skill 参考](./reference/skills.md)。

会话型 Inbox 的一轮对话可能拆成多项。下面是 `reme_read_inbox` 返回的一个 `items` 元素中的工具参数。将 `reme_shell` 对象原样传给同名工具。需要看图时，从 `reme_view_image` 数组中取一个对象传给同名工具。单张图也用数组，没有可用图片时省略该字段。消息型 Inbox 直接返回业务数据。

```json
{
  "reme_shell": {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"},
  "reme_view_image": [{"path": "remefs://resource/images/example.png"}]
}
```
