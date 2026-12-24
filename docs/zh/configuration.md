# 配置文件

只想写笔记、查项目摘要？用 `file_system` 就够了。还想让 ReMe 在后台读新对话、更新摘要？选 `default` 或它的模型变体。下面先改一个最容易看出效果的设置，让服务换个端口，并用中文介绍命令。

## 先选一份现成配置

| 你要做什么 | 启动命令 | 需要给 ReMe 配模型吗？ |
| --- | --- | --- |
| 操作文件、搜索、读已有摘要 | `reme start config=file_system` | 不需要 |
| 用 Codex 整理新对话 | `reme start` | 需要 |
| 用 AgentScope 整理 | `reme start config=default_as` | 需要 |
| 用 Claude Code 整理 | `reme start config=default_cc` | 需要 |

[文件预设](../../reme/builtin/config/file_system.yaml)也能查 `list_context`。[默认预设](../../reme/builtin/config/default.yaml)在它的基础上增加自动采集、整理和提醒。启用前先看[模型配置](./model_config.md)，确认允许把哪些对话交给模型。

## 写一份自己的配置

在启动目录新建 `mailer.yaml`。第一行的意思是“先照着文件预设来，下面只写我想改的地方”。

```yaml
extends: file_system
language: zh
service:
  host: 127.0.0.1
  port: 2444
```

在终端一启动。演示用单独的工作区，避免碰到正在使用的笔记。

```bash
reme start config=mailer.yaml workspace_dir=.reme-mailer
```

在终端二验证。第一条应该返回 `healthy`，第二条应该用中文解释 `shell`。命令名和参数名仍然用英文。

```bash
reme health_check port=2444
reme help job=shell port=2444
```

## 只想临时改一次怎么办？

在终端一按 Ctrl+C 停掉刚才的服务，再运行下面的命令。这次用 2555 端口，文件里写的 2444 不会被改掉。终端二也要换成 `reme health_check port=2555`。

```bash
reme start config=mailer.yaml workspace_dir=.reme-mailer service.port=2555
```

- **启动服务**时用 `service.port`，表示在哪儿等请求。**调用服务**时用 `port`，表示去哪里找它。点号表示配置里的下一层，见[参数解析](../../reme/config/arguments.py)。
- [配置合并](../../reme/config/loader.py)时，改 `service.port` 会保留 `service.host`。列表会整份替换。比如只写 `skills: [custom/team-review]`，原来的两项 Skill 就不在列表里了。更换组件的 `backend` 时要重新填写新后端需要的设置。

## 密钥、环境变量放在哪儿？

在启动目录的 `.env` 里一行写一项，例如 `LLM_MODEL_NAME=your-model-name`。配置里用 `${LLM_MODEL_NAME}` 读取这个值，`${LLM_MODEL_NAME:-fallback}` 表示没有定义时用 `fallback`。变量名要和配置里引用的名字一致。

[ReMe](../../reme/config/environment.py) 先看启动目录，再往上最多找五层，用找到的第一份 `.env`。终端里已经导出的同名变量优先。改完重新启动服务，别把密钥提交到仓库。

## 选择会话目录 {#roots}

直接运行 `reme start` 时，Codex 默认使用 `~/.codex/sessions`，Claude Code 默认使用 `~/.claude/projects`。选中的会话会发送给配置的模型。只想读取指定目录时，在启动命令中覆盖两个来源。

```bash
mkdir -p .reme-demo/codex .reme-demo/claude
reme start workspace_dir=.reme-demo/workspace \
  components.connector.local_codex.root="$PWD/.reme-demo/codex" \
  components.connector.local_claude.root="$PWD/.reme-demo/claude"
```

上例使用两个新的空目录。可以把 `root` 换成允许处理的日志根目录的绝对路径。命令行参数优先于 `REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS`。更换日志根目录时请使用新工作区，避免沿用旧来源的读取进度。详见[体验上下文](./quick_start_context.md#start)。

## 配置 Skill {#skills}

想让外部助手学会用 `reme`，见[接入你的 Agent](./quick_start_agent.md)。想让后台助手遵守团队整理规则，见 [Skill 配置](./skill_config.md)。只想限制能用哪些命令，见[服务与权限](./runtime.md)。

## 进阶设置

### 限制 Shell 和 Python 可用的命令 {#commands}

在文件系统的 `commands` 里写一次命令名，Shell 和 Python 就会共用这份白名单。例如，下面的配置允许两边使用 `cat`、`grep` 和 `rg`，也允许 Shell 通过 `python -c` 运行脚本。

```yaml
extends: file_system
components:
  file_system:
    default:
      commands: [cat, grep, rg, python]
```

**只给 Agent 一个 Shell 工具。** 设置 `service.jobs: [shell]`，或把 Agent 的 `job_tools` 设为 `[shell]`。默认仍可在 Shell 脚本里用 `python` 和 `python3`，二者共用 `python` 权限。没有独立 Python Job 时，沙箱继承 Shell 的授权。有同一文件系统上的 Python Step 时，即使该 Job 未对外发布，也要取两边权限的交集。要单独禁止 Shell 启动沙箱，从 Shell Step 的命令白名单中移除两个名字。

默认预设允许所有已注册的命令。省略 `commands` 会沿用上层配置。`commands: []` 禁用所有命令，独立的 `reme python` 仍能做计算。若要关闭 Python 入口，设置 `jobs.python.enabled: false`，Shell 里的 `python -c` 也会随之关闭。

如果希望 Python 只能在项目目录中读取和搜索文件，把下面这段追加到同一份配置中。直接运行的 Shell 仍可使用上面列出的命令。

```yaml
jobs:
  python:
    steps:
      - backend: fs_python_step
        commands: [cat, rg]
        read_paths: [project_dir]
        write_paths: []
```

在 `reme python` 中执行 `print(sorted(vars(reme)))`，会看到 `['cat', 'rg']`。Shell 的 `fs_shell_step` 也可以设置 `commands`。从 Shell 调用 Python 时，两边的限制同时生效。命令白名单只决定能运行哪些命令，[路径和写入权限](./runtime.md)另行检查。

升级旧配置时，删除 `python.exposed_ops` 和 Step 的 `ops`。只限制 Python 时，把原来的限制写入 `fs_python_step` 的 `commands`。已有多份限制时保留交集。`grep` 和 `rg` 是两条独立命令。

### 工具说明与语言

内置工具说明提供英文和中文，默认使用英文。在应用配置中设置 `language`，让 `reme help`、MCP 和 Agent 使用对应语言的工具说明。工具名和参数名保持不变。

命令和参数的默认说明写在 `description` 里，翻译写在 `description_<语言代码>` 里。ReMe 只取小写的主语言代码。例如，`zh-CN` 和 `ZH_cn` 都会选择 `description_zh`。翻译缺失或为空时使用默认说明。工具对外只返回选好的 `description`。

如果命令只执行一个步骤，就能直接用这个步骤自带的说明和参数表。比如 `manage_agent` 的[参数表](../../reme/steps/context_agent/manage.yaml)就是这样来的。想换说明，可以像下面这样单独改这一条命令。

```yaml
extends: default
language: zh
jobs:
  manage_agent:
    description: Check agent status and manage agents, project bindings and recording tasks.
    description_zh: 查看和启停 Agent，管理项目绑定和整理任务。
```

Prompt 和内置 Skill 也遵循相同的查找顺序。例如优先使用 `task_zh` 和 `reme-cli_zh/SKILL.md`，缺少时分别使用 `task` 和 `reme-cli/SKILL.md`。

有的命令会根据调用者的身份显示不同的说明。比如发送提醒的助手会看到如何撤销提醒，接收方会看到如何标记已读。

[Shell](https://reme.agentscope.io/zh/prompts#tool/shell) 和 [Python](https://reme.agentscope.io/zh/prompts#tool/python) 统一使用 Job 中的说明。写入受实际权限限制。Context Agent 读取本批输入后才能写入指定目录。

[apply_patch](https://reme.agentscope.io/zh/prompts#tool/apply_patch) 共用一份文件补丁说明，见[多文件示例](./memory_files.md#multiple)。Context Agent 的笔记编辑规则写在 `reme-record` 中，文件系统会保护 YAML 文件头和 `SUMMARY.md`。

### 如何读 Prompt 里的条件

方括号中的标签决定模型能看到哪些行。渲染时会去掉标签，工具本身仍会检查权限。任务指令提供目标路径，查询工具直接使用授权范围。

| 模板 | 条件 | 含义 |
| --- | --- | --- |
| manage_reminder | `[sender]`、`[recipient]` | 发送方查询、新增、撤销，接收方查询、标记已读 |
| read_inbox | `[harness]` | 如何读完本批会话原文、查看配图和引用关键证据 |
| read_inbox | `[message]` | 条目直接包含消息内容，字段由来源决定 |

`[harness]` 和 `[message]` 互斥。ReMe 根据 Agent 绑定的 Inbox 选择一种输入格式。两种格式都用空参数 `{}` 调用 [`read_inbox`](./context_agent.md#inbox)。任务指令中的 `{path}` 会替换为目标概览的实际路径。

## 配置 Agent 的系统提示词和工具

在 `components.agent_wrapper.<名称>` 中配置普通 Agent 的提示词和工具。省略 `base_system_prompt` 时，Wrapper 使用内置的多语言基础提示词。指定字符串会完整替换默认内容。下面的 Agent 只能调用 ReMe 的 `version` 工具。

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: codex
      model: ${LLM_MODEL_NAME:-qwen4-35b-a3b}
      base_system_prompt: 用一句话说明当前服务版本。
      job_tools: [version]
      native_tools: false
```

Context Agent 每批开启独立会话，使用 `components.context_agent.<名称>.job_tools` 并关闭原生工具。它从 `reme/components/context_agent/base.yaml` 继承 `system_prompt`，与 Wrapper 的 `base_system_prompt` 相互独立。子类可在[同名 YAML 文件](./plugins/domain_context_agent.md)中重写角色。

即使共享的 Wrapper 为普通会话开启了 `native_tools`，Context Agent 也只使用本批授权的 ReMe 工具。`reme-fs-mcp` 说明如何直接调用这些工具，无需另外连接 `/mcp`。AgentScope、Codex 和 Claude Code 分别通过函数工具、动态工具和进程内 MCP 注册相同的 Job。

角色说明后的“可用的 ReMe 技能”只列出当前 Agent 选用的 Skill，按配置顺序展示 `name`、`description` 和 `path`。需要时，Agent 用 ReMe Shell 执行 `cat <path>` 读取完整的 `SKILL.md`。任务模板单独生成用户消息，更换 `TASK.md` 不会改变系统提示词。

**改了提示词，为什么旧对话没变？** Codex 继续或复制旧对话时，会沿用原来的系统提示词。改过工具或提示词后，新开一次对话再试。AgentScope 和 Claude Code 则按当前配置准备请求。ReMe 每一轮都会重新检查工具权限。

把这些设置写进配置文件。`reply`、`reply_stream` 和 `create_session` 都不接受临时更换提示词和工具的参数。

## 确认启动结果

在另一个终端运行 [`reme help`](../../reme/steps/system/help.py)。如果还在用上面的临时端口，运行 `reme help port=2555`。使用 `file_system` 时能看到 `shell`、`python` 和 `list_context`。换用 `default` 后，默认还会看到 `manage_agent`。如果设置了服务白名单，可见命令会更少。

- 想把同一项目的多个目录连起来，先[配置项目映射](./project_memory.md)。
- 想知道助手有没有在干活，先看[运行状态](./manage_agent.md#status)。要核对某次对话记下了什么，再[按会话编号查摘要](./context.md#list-context)。
- 命令不存在或查询为空时，按[排障指南](./troubleshooting.md)检查服务和授权。
