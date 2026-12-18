# Context Agent 如何完成一轮任务

以 `auto_memory` 为例。Connector 的新消息进入收件箱后，Agent 领取同一会话的待处理内容，加载任务和 Skill，在允许的路径内阅读材料、更新笔记，成功后确认批次。中断时，之前的文件写入可能仍然有效。任务应先读已有记录再更新。

## 查看生效的任务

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
