## 怎么查一个命令？

比如你想让助手查邮件项目的摘要。先在服务运行时试这两条命令。第一条看服务支持哪些参数，第二条实际查询。

```bash
reme help job=list_context
reme list_context type=project project_name=mailer
```

同一件事，从三个入口调用时写法稍有不同。

| 入口 | 调用方式 | 参数 |
| --- | --- | --- |
| [CLI](../integration.md) | `reme list_context` | `type=project project_name=mailer` |
| [MCP](../mcp.md) | `reme_list_context` | `{"type":"project","project_name":"mailer"}` |
| [HTTP](../http_api.md) | `POST /list_context` | `{"type":"project","project_name":"mailer"}` |

## 复制命令前先看这里 {#examples}

按需要选一条命令试就行。建议用演示工作区，下面的写入和上传会保留在服务里。

| 想试哪组命令 | 先准备什么 |
| --- | --- |
| `shell`、`search`、`python` 等只读示例 | 写好[两份邮件笔记](../quick_start.md#notes)。还没加标签或引用时，标签和链接查询可能为空 |
| `apply_patch` 和 `update_frontmatter` | 先[新建草稿](../memory_files.md#draft)。补丁只执行一次，再改文件头。两步都不会改动快速开始的笔记 |
| `upload`、`download`、`view_image` | 在本机当前目录准备 `plan.md`，`pwd -P` 会取到目录的真实路径，先上传再下载，保留 `copy.md` 作为新文件名。要看图，把自己的 `board.png` 也[上传](../integration.md#file-transfers)到 `remefs://project/mailer/board.png` |
| `manage_agent`、`manage_reminder` | 启动[上下文服务](../quick_start_context.md#start)。先查状态，再决定是否[绑定真实项目目录](../project_memory.md#bind)或[处理提醒](../reminder.md#review) |

## 读参数表时看这三点

1. **在哪种服务上能用？** `file_system · default` 表示两份内置配置都有这个命令。只有 `default` 时，文件服务上找不到它。你自己的服务还可能[限制命令](../runtime.md)。
2. **什么时候必填？** 比如 `manage_agent` 只是列出助手时不需要任务正文，选 `action=update_task` 时就要提供 `task`。表里的操作名说明该条件在什么时候生效。
3. **参数是什么类型？** 比如绑定目录的 `paths` 是数组，只有一个目录也写成 `["/work/mailer"]`。CLI 用单引号把整个数组包起来，HTTP 直接传 JSON 数组。

查到空列表和调用失败是两回事。项目还没有摘要时，查询也能成功。需要区分这两种结果，CLI 加 `cli_json=true` 查看 `success`，HTTP 直接读响应里的 `success`。

本页由[生成脚本](../../../github-pages/scripts/generate-content.mjs)根据[文件配置](../../../reme/builtin/config/file_system.yaml)、[默认配置](../../../reme/builtin/config/default.yaml)和[操作参数](../../../reme/steps/context_agent/manage.yaml)生成。实际可用的命令以当前服务的 `reme help` 为准。
