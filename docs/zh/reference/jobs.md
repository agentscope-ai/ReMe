## 怎么查一个命令？

先查参数，再读邮件项目的摘要。

```bash
reme help name=list_context
reme list_context type=project project_name=mailer
```

`project_name` 需要搭配 `type=project`。查询成功但 `project.items` 为空时，说明没有找到可读的摘要。使用其他客户端时，见[三种调用方式](../guide.md#choose)。

托管服务默认隐藏 [`manage_service`](../http_api.md#restart)，本地可用 `reme daemon status` 检查状态。

## 复制命令前先看这里 {#examples}

按需要选一条命令试就行。建议用演示工作区，下面的写入和上传会保留在服务里。

| 想试哪组命令 | 先准备什么 |
| --- | --- |
| `shell`、`search`、`python`、`traverse` | 写好[两份笔记](../quick_start.md#notes)，再[添加引用](../quick_start.md#summary) |
| `list_tags` | 写入[带标签的示例笔记](../memory_search.md#tags) |
| `list_context` | 按[练习来源](../context.md#examples)选择会话或项目摘要 |
| `apply_patch` 和 `update_frontmatter` | 先[新建草稿](../memory_files.md#draft)。补丁只执行一次，再改文件头。两步都不会改动快速开始的笔记 |
| `upload`、`download`、`view_image` | 在本机当前目录准备 `plan.md`，`pwd -P` 会取到目录的真实路径，先上传再下载，保留 `copy.md` 作为新文件名。要看图，把自己的 `board.png` 也[上传](../integration.md#file-transfers)到 `remefs://project/mailer/board.png` |
| `manage_agent` / `manage_project`、`reminder_inbox` | 启动[上下文服务](../quick_start_context.md#start)。先查状态，再决定是否[绑定真实项目目录](../project_memory.md#bind)或[处理提醒](../reminder.md#review) |

## 读参数表时看这三点

1. **在哪种服务上能用？** `plugins=["file-system"]` · `default` 表示文件服务和默认服务都有这个命令。只有 `default` 时，文件服务上找不到它。你自己的服务还可能[限制命令](../runtime.md)。
2. **什么时候必填？** 比如 `manage_agent` 只是列出助手时不需要任务正文，选 `action=update_task` 时就要提供 `task`。表里的操作名说明该条件在什么时候生效。
3. **参数是什么类型？** 比如绑定目录的 `paths` 是数组，只有一个目录也写成 `["/work/mailer"]`。CLI 用单引号把整个数组包起来，HTTP 直接传 JSON 数组。

本页由[生成脚本](../../../github-pages/scripts/generate-content.mjs)根据[文件系统插件清单](../../../reme/plugins/file_system/plugin.yaml)、[默认配置](../../../reme/builtin/config/default.yaml)和[操作参数](../../../reme/plugins/context/steps/manage_agent.py)生成。实际可用的命令以当前服务的 `reme help` 为准。
