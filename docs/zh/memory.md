# 记忆范围

## 同一句话应该记在哪里？

“先保留一次重试”对邮件项目有效。接手本次会话的人需要知道还要测什么，其他项目却未必沿用这条规则。

[默认配置](../../reme/builtin/config/default.yaml)把同一轮对话的引用送进三个[收件箱](../../reme/plugins/context/components/inbox/harness.py)。每个助手按自己的范围判断是否值得记录。

![三个内置 Agent 分别整理会话、项目和全局记忆](../figure/reme5/scopes.svg)

| Agent | 默认目录 | 值得留下的内容 |
| --- | --- | --- |
| `auto_memory` | `session/<harness>/<session_id>/` | 本次要解决的问题、已验证的进展和下一步 |
| `auto_project` | `project/<project_name>/` | 多次讨论后仍适用的项目约定、理由和例外 |
| `auto_dream` | `global/` | 换个项目仍适用的偏好和习惯 |
| `auto-finance` 插件 | `plugin/auto-finance/` | 重要市场变化、依据和待确认的影响 |

## 如何从一轮对话找到目录 {#match}

[会话记忆](../../reme/plugins/context/components/agent/memory.py)使用来源和会话 ID 共同定位。即使两个客户端碰巧都使用 `s42`，[会话标识](../../reme/plugins/context/schema/session.py) `codex/s42` 和 `claude_code/s42` 也会指向不同目录。

[项目记忆](../../reme/plugins/context/components/agent/project.py)根据来源记录的工作目录查找绑定。假设 `/work` 绑定到 `platform`，`/work/mailer` 和 `/review/mail` 都绑定到 `mailer`。

| 对话发生的工作目录 | 项目归属 | 原因 |
| --- | --- | --- |
| `/work/mailer/tests` | `mailer` | 多个祖先目录命中，选择最深的一层 |
| `/review/mail` | `mailer` | 两份检出目录可以共享同一个项目 |
| `/work/payments` | `platform` | 只命中上级目录 |
| `/tmp/demo` | 无 | 项目 Agent 跳过这一轮，其他 Agent 仍独立处理 |

项目笔记与工作目录的绑定分开保存。匹配不到目录时，见[绑定和迁移](./project_memory.md#bind)。[领域插件](../../reme/plugins/context/components/agent/plugin.py)按助手名保存自己的记忆。

### 如何判断长期偏好？

`auto_dream` 可以直接记录用户明确要求跨项目沿用的偏好。推断出的习惯要有多个独立场景支持。单次要求和项目配置留在会话或项目中。

未确认的观察可写入 `global/DRAFT.md`，在正文、描述和标签中注明草稿。草稿可搜索。确认后移入摘要或主题，用户否认时只删对应猜测，不推断相反偏好。

## 一份能直接交接的摘要

服务按需创建空的 `SUMMARY.md`。有结论时直接写正文，不加 YAML 文件头。[上下文索引](./indexes/context.md)跳过空摘要，将非空正文作为 [`summary`](./context.md) 返回。下面是 `project/mailer/SUMMARY.md` 的示例。

```markdown
自动重试复用请求编号。用户主动重发时才换编号。同一进程内已验证去重，重启后还没测，先不增加重试次数。详见 [[./重试验证.md|验证条件]]。
```

一小段写清现状、适用范围和下一步。把长测试过程移到主题笔记，标明环境差异，例如“模拟器通过，真机超时”。

## 按需拆出的主题

复杂的内容放在同目录的 `重试验证.md`。文件名就是主题名称。`list_frontmatter` 能快速查看描述和标签。

```markdown
---
description: 同一进程内用相同请求编号重试只投递一次，重启后能否去重还没测。
memory_tags: [重试, 去重]
---

服务端接收邮件 42 后客户端超时。换新编号会再投递一次，复用原编号只投递一次。

## 依据

- 同进程测试 `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
```

## 每批都可以整理旧记忆

每批先读摘要和主题目录，再按需核对原文。

| 情况 | 处理 |
| --- | --- |
| 多篇笔记回答同一问题 | 合并，保留不同条件、例外和证据 |
| 旧结论已被纠正 | 同步修改摘要、主题和描述，移除已完成的待办 |
| 再次确认同一事实 | 信息和出处已够用就保留原样 |
| 旧笔记已无独立价值 | 先核对保留内容和引用，再决定能否删除 |

保留手写原文、仍适用的旧约定和 `SUMMARY.md`。证据只写一次，拆出主题后用链接代替摘要里的重复内容。无法核实或修复引用时保留原件。

例如，后来测出重启后也能去重，就更新上例的摘要、主题正文和描述，删掉已完成的测试待办。测试通过并不代表已经同意增加重试次数。详见 [reme-record](https://reme.agentscope.io/zh/prompts/skills#skill/reme-record)。

继续看[数据采集](./data_collection.md)，了解一轮对话怎样变成可以回查的证据。
