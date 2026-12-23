# Skill 配置

Skill 是一份给助手看的操作说明。比如你希望助手整理评审记录时，每项待办都写清楚谁负责，就可以把这条规则放进 Skill。它能教助手怎么做，能不能读写某个文件仍由[权限](./runtime.md)决定。

**如果只想让一个项目多记一件事**，比如“每次改重试次数，都记下谁确认、是否测过重启”，可以直接[改这个项目的整理任务](./manage_agent.md#task)。如果好几个助手都要用同一套评审步骤，再写成 Skill，日后只需改一份说明。

## 先分清给谁用

| Skill | 用途 | 谁会用到 |
| --- | --- | --- |
| [`reme-cli`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-cli) | 教助手用 `reme` 命令查笔记、写文件、看服务状态 | 外部 Agent |
| [`reme-fs-mcp`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-fs-mcp) | 教后台助手用已有工具读文件、看图片和改笔记 | `auto_memory`、`auto-project`、`auto-dream`、`auto-finance` 插件 |
| [`reme-record`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-record) | 教助手写摘要、整理主题笔记、留下原文出处 | `auto_memory`、`auto-project`、`auto-dream`、`auto-finance` 插件 |

如果你想让正在聊天的 Codex 或 Claude Code 调用 ReMe，按[接入你的 Agent](./quick_start_agent.md#skill)把 `reme-cli` 装进项目即可。下面改的是 ReMe 自己在后台整理会话的助手 `auto_memory`。

## 1. 先写一份团队说明

假设使用 Local 存储，工作区是启动目录下的 `.reme-review`。先建好目录，再用编辑器在里面新建 `SKILL.md`。已有同名文件时先看原文。

```bash
mkdir -p .reme-review/skills/custom/team-review
```

```markdown
---
name: team-review
description: 整理团队评审记录时核对结论、负责人和待办事项。
---

每项待办保留负责人和确认时间。没有明确负责人时写“待认领”。
```

[ReMe](../../reme/components/context_agent/catalog.py) 会核对 `name` 是否和目录名 `team-review` 一致，`description` 不能为空。描述要说清楚什么时候用，横线下面的正文再写具体做法。其他存储后端需要把文件写到对应的工作区路径。

## 2. 只给会话助手添加这份说明

在启动目录保存 `review.yaml`。列表会整体替换，所以把原来的两项也写上。这样 `auto_memory` 多了一个 Skill，项目和全局助手保持原样。

```yaml
extends: default
components:
  context_agent:
    auto_memory:
      skills: [reme-fs-mcp, reme-record, custom/team-review]
```

如果平时用 `default_as` 或 `default_cc`，就把第一行改成继承对应的预设。先[配好模型](./model_config.md)，确认允许处理的[会话目录](./configuration.md#roots)，再停止旧服务并启动新配置。

```bash
reme start config=review.yaml workspace_dir=.reme-review
```

## 3. 看助手有没有用上新规则

在新对话里说“今天评审决定补两项测试。小林负责重试测试，重启测试还没人认领”。等对话结束并完成整理，再在另一个终端查最近的摘要。

```bash
reme list_context type=session limit=3
```

找到对应会话，检查摘要或同目录的主题笔记有没有区分“小林负责”和“待认领”。想确认助手是否真的打开了说明，可以在可用的工具调用记录里找下面这条命令。它由后台助手在本批任务中执行，普通 CLI 没有这份额外权限。

```text
cat remefs://skills/custom/team-review/SKILL.md
```

## 改完文件要重启吗？

[后台助手](../../reme/components/context_agent/base.py)先看到名称、描述和路径，需要时才读完整正文。选中了某个 Skill，也不代表每轮都要打开它。

| 引用 | Agent 可读的路径 | 何时更新 |
| --- | --- | --- |
| `reme-record` | `remefs://skills/builtin/reme-record/SKILL.md` | 升级后重启服务，从包内读取对应语言的版本 |
| `custom/team-review` | `remefs://skills/custom/team-review/SKILL.md` | 下一个使用它的批次自动检查文件版本 |

- **只改说明正文**，等下一批任务。已经开始的这批和它的重试仍用原来的版本。
- **增加或删除 Skill**，改 `skills` 列表后重新加载配置。`skills: []` 会清空该助手的列表。同一个助手不能选择两个同名 Skill。
- **助手知道名字却打不开文件**，检查 `job_tools` 有没有 `shell`，是否允许 `cat`。自定义工具列表也要保留 `read_inbox`。需要提醒工具时，检查 `personal_agent_id`。
