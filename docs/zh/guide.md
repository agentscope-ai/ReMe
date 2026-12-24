# 使用导览

你或助手能运行终端命令，就从 [CLI](./integration.md) 开始。想在助手的设置里添加工具服务，按 [MCP](./mcp.md) 填写地址。从自己的应用调用 ReMe，使用 [HTTP API](./http_api.md)。

## 想用 ReMe 做什么？ {#tasks}

| 目标 | 操作与验证 |
| --- | --- |
| 让助手记住项目约定 | [接入你的 Agent](./quick_start_agent.md)，在新会话里让它读回约定，核对原文和保存路径。 |
| 写下笔记，再按关键词找回 | [选工作区](./file_system.md)，[写下笔记](./memory_files.md)，再[搜关键词](./memory_search.md)找回那句话。 |
| 合并多份笔记里的重复待办 | 用 [Shell](./shell.md) 找到原文，再用 [Python](./python.md) 去重，保留每项任务的文件名和行号。 |
| 自动整理对话 | [配置模型](./model_config.md)，[选择允许读取的会话目录](./connector.md#start)，在[最近的摘要](./context.md#recent)里找出刚才的决定。 |
| 让多个会话共用项目决定 | [绑定工作目录](./project_memory.md#bind)，查看[整理进度](./manage_agent.md#status)，确认新决定出现在[项目摘要](./project_memory.md#verify)里。 |
| 处理待确认的事项 | 打开[提醒收件箱](./reminder.md#review)，核对提醒的来源和处理状态。 |
| 把服务搬到另一台机器 | 先[备份并验证恢复](./backup.md)，再[部署服务](./deployment.md)，确认能读回旧笔记，权限仍然生效。 |

## 用不同的客户端查同一份摘要 {#choose}

假设你要查 `mailer` 项目的决定。让客户端连到同一个 ReMe 服务，任选一种方式试试。

- **[CLI](./integration.md)**　在终端运行 `reme list_context type=project project_name=mailer`，查看输出里的 `project.items`。
- **[MCP](./mcp.md)**　让助手调用 `reme_list_context`，传入 `{"type":"project","project_name":"mailer"}`。展开工具调用，核对摘要和路径。
- **[HTTP API](./http_api.md)**　向 `/list_context` 发送 POST 请求，请求体用上面的 JSON。检查返回的 `success` 和 `answer.project.items`。

新工作区还没有项目摘要，看到空列表很正常。想先确认服务能用，可以[检查连接](./installation.md#verify)。

## 配置与排查 {#reference}

- 需要更改默认设置，先选[配置文件](./configuration.md)。想让多个助手遵循同一套整理步骤，看 [Skill 配置](./skill_config.md)。
- 想限制谁能连接、能用哪些工具，看[服务与权限](./runtime.md)。
- 查命令参数和调用示例，看 [Job API](./reference/jobs.md)。命令执行失败时，按[常见问题](./troubleshooting.md)排查。
