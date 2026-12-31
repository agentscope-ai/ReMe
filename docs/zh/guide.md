# 使用导览

## 第一次使用 {#first-run}

第一次使用先[选一个练习](./introduction.md)并[验证服务](./installation.md#verify)。已有工作区可以直接按任务查找，或[选择调用方式](#choose)。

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

多个客户端要共享正在运行的工作区时，选前三种。应用独占一个工作区时，可以直接嵌入 ReMe。

| 入口 | 怎样调用 `list_context` | 从哪里取结果 |
| --- | --- | --- |
| [CLI](./integration.md) | `reme list_context type=project project_name=mailer` | 终端输出的 `project.items` |
| [HTTP](./http_api.md) | 向 `/jobs/list_context` 发送 JSON | 先看 `success`，再取 `answer.project.items` |
| [MCP](./mcp.md) | 调用同名工具，参数同 HTTP | 客户端的工具结果 |
| [Python 应用](./embedding.md) | `await app.call("list_context", type="project", project_name="mailer")` | `result.answer["project"]["items"]` |

要查询上表中的项目，先[保存一份项目摘要](./quick_start.md#summary)。只做过 README 练习时，请改查[会话摘要](./context.md#examples)。

## 配置与排查 {#reference}

- 更改启动参数，看[配置文件](./configuration.md)。选择[模型后端](./model_config.md)。让后台助手遵循团队的整理规则，看 [Skill 配置](./skill_config.md)。
- 限制谁能连接、能用哪些工具、能读写哪些目录，看[服务与权限](./runtime.md)。
- 查命令参数和调用示例，看 [Job API](./reference/jobs.md)。命令执行失败时，按[常见问题](./troubleshooting.md)排查。
