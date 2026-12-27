# 使用导览

## 第一次使用 {#first-run}

先[启动文件服务](./installation.md#start)。当 `reme health_check` 返回 `"ready": true`，按目标选一个练习。每个练习都能从空工作区开始。

| 练习 | 准备工作 | 如何确认成功 |
| --- | --- | --- |
| [体验记忆](./quick_start.md) | 准备两个终端 | 找到原始笔记，读回保存的项目决定。 |
| [接入你的 Agent](./quick_start_agent.md) | 保持文件服务运行，使用能执行终端命令的 Agent | 在新会话中读回上次写下的笔记。 |
| [自动整理对话](./quick_start_context.md) | 停掉文件服务，[选择模型](./model_config.md)和[允许读取的日志目录](./connector.md#start)，再启动完整服务 | 在同一会话里补充证据，检查摘要是否更新。 |

## 按任务查找 {#tasks}

| 我想…… | 从这里开始 |
| --- | --- |
| 把笔记交给另一个助手接着用 | [接入你的 Agent](./quick_start_agent.md)，在新会话里核对笔记原文和路径。 |
| 写一份笔记，方便以后查找 | 先确认[笔记存在哪儿](./file_system.md)，再[写正文、加标签](./memory_files.md)，用[关键词或标签](./memory_search.md#tags)找回它。 |
| 合并多篇笔记的待办 | 用 [Shell](./shell.md) 找出带行号的原文，再用 [Python](./python.md) 合并重复项，保留出处。 |
| 接着昨天的工作 | 有现成摘要时，直接[查看最近的会话](./context.md#recent)。要把多个仓库的决定汇总起来，先[绑定项目目录](./project_memory.md#bind)。 |
| 检查后台整理进度 | 先看[有没有读到新对话](./connector.md#check)，再看[后台助手是否在处理](./manage_agent.md#status)。需要你决定的事项可以在[提醒收件箱](./reminder.md#review)里查看。 |
| 长期运行服务 | 用 Docker Compose [部署服务](./deployment.md)，重启后从原路径读回一份笔记。 |

## 选一种接入方式 {#choose}

以[体验记忆](./quick_start.md#summary)里保存的 `mailer` 项目决定为例。保持原服务运行，按你使用的客户端选一种方式。

- **[CLI](./integration.md)**　在终端执行 `reme list_context type=project project_name=mailer`，看 `project.items`。
- **[MCP](./mcp.md)**　让助手调用 `list_context`，参数为 `{"type":"project","project_name":"mailer"}`。展开工具调用记录，核对返回的摘要。
- **[HTTP API](./http_api.md)**　从程序向 `/jobs/list_context` 发送 POST 请求，正文与 MCP 参数相同。先看 `success`，再读 `answer.project.items`。

练习里的摘要以 `Keep one retry` 开头，路径是 `remefs://project/mailer`。如果你做的是 README 里的练习，保存的是[会话摘要](./context.md#examples)，项目列表可以为空。

## 配置与排查 {#reference}

- 更改启动参数，看[配置文件](./configuration.md)。让后台助手遵循团队的整理规则，看 [Skill 配置](./skill_config.md)。
- 限制谁能连接、能用哪些工具、能读写哪些目录，看[服务与权限](./runtime.md)。
- 查命令参数和调用示例，看 [Job API](./reference/jobs.md)。命令执行失败时，按[常见问题](./troubleshooting.md)排查。
