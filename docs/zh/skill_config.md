# Skill 配置

多个后台助手需要遵循同一套操作步骤时，把步骤写成 Skill。只想给某个项目补一条规则，直接[修改项目任务](./manage_agent.md#task)。工具和文件权限由[服务配置](./runtime.md)控制。

## 先分清给谁用

- 正在聊天的助手需要通过终端操作 ReMe，在项目里[安装 `reme-cli`](./quick_start_agent.md#skill)。
- ReMe 的后台助手用 [`reme-fs-mcp`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-fs-mcp) 操作文件，用 [`reme-record`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-record) 整理摘要和出处。下面给会话助手 `auto_memory` 增加一份评审说明。

## 内置和自定义 Skill

Context 按每个助手的 `skills` 列表加载文件。两种写法都要显式列出，助手再按需读取正文。

只要 `skills` 非空，助手的 `job_tools` 就必须包含 `shell`，且 Shell Job 必须启用。运行 `reme config check` 可以提前发现缺少授权的助手。无需读取 Skill 的助手可以设置 `skills: []` 并移除 `shell`。

| `skills` 中的名称 | 来源 | 本批次可读的文件 |
| --- | --- | --- |
| `reme-record` | 随 ReMe 发布的内置 Skill，按配置语言选择 | `remefs://skills/builtin/reme-record/SKILL.md` |
| `custom/team-review` | 工作区中的自定义 Skill | `remefs://skills/custom/team-review/SKILL.md` |

自定义文件不会覆盖同名内置文件。同一个助手不能同时选用两个同名 Skill。

[本地 Skill 组件](../../reme/plugins/context/components/skill_catalog/local.py)通过 `skill_roots` 指定可用目录。[默认配置](../../reme/builtin/config/default.yaml) 包含以下两个目录。每批只向 Shell 提供选中的文件，Shell 按通用文件权限读取临时只读副本。

```yaml
extends: default
components:
  skill_catalog:
    default:
      settings:
        skill_roots:
          - remefs://skills/builtin
          - remefs://skills/custom
```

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

[ReMe](../../reme/plugins/context/components/skill_catalog/local.py) 会核对 `name` 是否和目录名 `team-review` 一致，`description` 不能为空。描述要说清楚什么时候用，横线下面的正文再写具体做法。其他存储后端需要把文件写到对应的工作区路径。

## 2. 只给会话助手添加这份说明

在启动目录保存 `review.yaml`。列表会整体替换，所以把原来的两项也写上。这样 `auto_memory` 多了一个 Skill，项目和全局助手保持原样。

```yaml
extends: default
components:
  context_agent:
    auto_memory:
      settings:
        skills:
          - reme-fs-mcp
          - reme-record
          - custom/team-review
```

按[模型配置](./model_config.md)选择继承的预设（`default`、`default_as` 或 `default_cc`）。停止旧服务后，下面的命令只采集 Codex 新对话。如需只采集 Claude Code，把 `watch_claude` 换成 `watch_codex`。启动前确认[允许采集的目录](./connector.md#start)。

```bash
reme start config=review.yaml workspace.root=.reme-review jobs.watch_claude.enabled=false
```

## 3. 看助手有没有用上新规则

在新对话里说“今天评审决定补两项测试。小林负责重试测试，重启测试还没人认领”。等对话结束并完成整理，再在另一个终端查最近的摘要。

```bash
reme list_context type=session limit=3
```

找到对应会话，检查摘要或同目录的主题笔记有没有区分“小林负责”和“待认领”。想确认助手是否真的打开了说明，可以在可用的工具调用记录里找下面这条命令。助手读取的是本批任务的临时只读文件。单独启动的 CLI 看不到这个临时副本。

```text
cat remefs://skills/custom/team-review/SKILL.md
```

## 改完文件要重启吗？

每批开始时，[后台助手](../../reme/plugins/context/components/agent/context.py)在 [`read_inbox` 的工具说明](../../reme/plugins/context/steps/read_inbox.py)中看到可用 Skill 的名称、描述和路径。需要时才读取对应的 `SKILL.md`。更新 Skill 不会改写助手的角色或任务正文。

- **只改说明正文**，等下一批任务。已经开始的这批和它的重试仍用原来的版本。
- **增加或删除 Skill**，改 `skills` 列表后重新加载配置。`skills: []` 会清空该助手的列表。
- **助手知道名字却打不开文件**，检查 `job_tools` 有没有 `shell`，是否允许 `cat`。自定义工具列表也要保留 `read_inbox`。
