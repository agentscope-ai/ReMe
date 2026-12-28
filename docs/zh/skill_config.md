# Skill 配置

多个后台助手需要遵循同一套操作步骤时，把步骤写成 Skill。只想给某个项目补一条规则，直接[修改项目任务](./manage_agent.md#task)。工具和文件权限由[服务配置](./runtime.md)控制。

## 先分清给谁用

- 正在聊天的助手需要通过终端操作 ReMe，在项目里[安装 `reme-cli`](./quick_start_agent.md#skill)。
- ReMe 的后台助手用 [`reme-fs-mcp`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-fs-mcp) 操作文件，用 [`reme-record`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-record) 整理摘要和出处。下面给会话助手 `auto_memory` 增加一份评审说明。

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

[ReMe](../../reme/plugins/context_agent/components/catalog.py) 会核对 `name` 是否和目录名 `team-review` 一致，`description` 不能为空。描述要说清楚什么时候用，横线下面的正文再写具体做法。其他存储后端需要把文件写到对应的工作区路径。

## 2. 只给会话助手添加这份说明

在启动目录保存 `review.yaml`。列表会整体替换，所以把原来的两项也写上。这样 `auto_memory` 多了一个 Skill，项目和全局助手保持原样。

```yaml
extends: default
components:
  context_agent:
    auto-memory.auto_memory:
      settings:
        skills:
          - reme-fs-mcp
          - reme-record
          - custom/team-review
```

按[模型配置](./model_config.md)选择继承的预设（`default`、`default_as` 或 `default_cc`）。停止旧服务后，下面的命令只采集 Codex 新对话。如需只采集 Claude Code，把 `watch_claude` 换成 `watch_codex`。启动前确认[允许采集的目录](./connector.md#start)。

```bash
reme start config=review.yaml workspace.root=.reme-review jobs.connector-harness.watch_claude.enabled=false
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

[后台助手](../../reme/plugins/context_agent/components/agent/base.py)先看到名称、描述和路径，需要时才读完整正文。选中了某个 Skill，也不代表每轮都要打开它。

| 引用 | Agent 可读的路径 | 何时更新 |
| --- | --- | --- |
| `reme-record` | `remefs://skills/builtin/reme-record/SKILL.md` | 服务按语言设置从包内读取 |
| `custom/team-review` | `remefs://skills/custom/team-review/SKILL.md` | 下一个使用它的批次自动检查文件版本 |

- **只改说明正文**，等下一批任务。已经开始的这批和它的重试仍用原来的版本。
- **增加或删除 Skill**，改 `skills` 列表后重新加载配置。`skills: []` 会清空该助手的列表。同一个助手不能选择两个同名 Skill。
- **助手知道名字却打不开文件**，检查 `job_tools` 有没有 `shell`，是否允许 `cat`。自定义工具列表也要保留 `read_inbox`。需要提醒工具时，检查 `refs.personal`。
