# 选择配置

| 预设 | 适用场景 | 数据来源 |
| --- | --- | --- |
| [file_system](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml) | 已有 Agent 通过 CLI 或 MCP 操作文件 | 主动写入或导入的内容 |
| [default](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) | 会话概览、项目记忆和提醒 | 继承文件系统，增加会话采集和模型处理 |

`reme start` 默认选择 `default`。只需要文件操作时显式使用 `config=file_system`。

## 安全试用 Context Agent

默认会读取 `~/.codex/sessions` 和 `~/.claude/projects`，选中的内容会发送给配置的模型。先在本机设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_NAME`，使用兼容 OpenAI 的服务。不要提交密钥。以下命令在仓库根目录启动，先把两个输入目录指向空目录。

```bash
python -m pip install -e ".[core]"
mkdir -p .reme-shell-demo/input/codex .reme-shell-demo/input/claude
export REME_CODEX_SESSIONS="$PWD/.reme-shell-demo/input/codex"
export REME_CLAUDE_PROJECTS="$PWD/.reme-shell-demo/input/claude"
reme start config=default workspace_dir=.reme-shell-demo/context
```

空目录不会产生记忆。要启用采集，请在启动前选择允许处理的日志目录，启动后在其中产生新会话。详见[会话与长期记忆](./connector.md)。

## 自定义配置

在工作目录创建 `mailer.yaml`。用 `extends: default` 继承内置配置，只写要调整的部分。映射可以局部覆盖，列表会整体替换。启动时可以传入 `workspace_dir=...`，也可以用点号覆盖嵌套设置。下面的例子让服务仅监听本机的 2444 端口。

```yaml
extends: default
service:
  host: 127.0.0.1
  port: 2444
```

停止原服务，在同一终端运行 `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context`。从第二个终端用 `reme health_check port=2444` 验证。下文命令均假定使用默认端口 2333。

## 工具说明与语言

内置工具说明提供英文和中文，默认使用英文。在应用配置中设置 `language`，让 `reme help`、MCP 和 Agent 使用对应语言的工具说明。工具名和参数名保持不变。

Job 和参数 Schema 都用 `description` 写默认说明，用 `description_<语言代码>` 写翻译。ReMe 只取小写的主语言代码。例如，`zh-CN` 和 `ZH_cn` 都会选择 `description_zh`。翻译缺失或为空时使用默认说明。工具对外只返回选好的 `description`。

```yaml
extends: default
language: zh
jobs:
  manage_agent:
    description: Check agent status and manage agents, project bindings and recording tasks.
    description_zh: 查看和启停 Agent，管理项目绑定和整理任务。
```

Prompt 和内置 Skill 也遵循相同的查找顺序。例如，先找 `shell_description_zh` 和 `reme_zh/SKILL.md`，缺少时分别使用 `shell_description` 和 `reme/SKILL.md`。

动态描述由单个 Step 的 `get_description(scope)` 提供。省略 Job 的说明时，Step 用 `self.prompt.prompt_format()` 渲染同名 YAML 文件中的模板。多步骤工作流可在 Job 中描述整体用途。

[Shell 原始模板](./prompts.md#tool/shell)按权限区分可写和只读两种说明。普通调用可在 Job 中覆盖默认说明。Context Agent 优先使用 Step 的只读说明，任务指令会指定本批次的目标路径。改写说明不会增加权限。

[apply_patch](./prompts.md#tool/apply_patch) 共用一份文件补丁说明，见[多文件示例](./file_system.md#用一份补丁修改多个文件)。Context Agent 的笔记编辑规则写在 `record-skill` 中，文件系统会保护 YAML 文件头和 `OVERVIEW.md`。

### 如何读 Prompt 里的条件

方括号中的标签决定模型能看到哪些行。渲染时会去掉标签，工具本身仍会检查权限。任务指令提供目标路径，查询工具直接使用授权范围。

| 模板 | 条件 | 含义 |
| --- | --- | --- |
| Shell、Python | `[writable]`、`[readonly]` | 可写或只读 |
| manage_reminder | `[sender]`、`[recipient]` | 发送方查询、新增、撤销，接收方查询、标记已读 |
| read_inbox 和任务指令 | `[harness]` | 会话条目提供读取原文和图片的参数 |
| read_inbox 和任务指令 | `[message]` | 条目直接包含消息内容，字段由来源决定 |
| 任务指令 | `[session_notes]`、`[project_notes]`、`[global_notes]` | 分别用于会话、项目和跨项目笔记 |

`[harness]` 和 `[message]` 互斥。ReMe 根据 Agent 绑定的 Inbox 选择一种输入格式。两种格式都用空参数 `{}` 调用 [`read_inbox`](./context_agent.md#inbox)。任务指令中的 `{path}` 会替换为目标概览的实际路径。

## 配置 Agent 的系统提示词和工具

在 `components.agent_wrapper.<名称>` 中配置提示词和工具。省略 `base_system_prompt` 时，Wrapper 使用内置的多语言基础提示词。指定字符串会完整替换默认内容。下面的 Agent 只能调用 ReMe 的 `version` 工具。

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: agentscope
      as_llm: default
      base_system_prompt: 用一句话说明当前服务版本。
      job_tools: [version]
      native_tools: false
```

Context Agent 每批开启独立会话，使用 `components.context_agent.<名称>.job_tools` 并关闭原生工具。系统提示词由基础提示词和该 Agent 配置的 `skills` 正文按顺序组成。用户消息由一份完整的任务模板渲染。更换 `TASK.md` 不会改变系统提示词。

保持提示词和工具定义稳定有利于复用 KV Cache。`reply`、`reply_stream` 和 `create_session` 不接受临时覆盖。ReMe 每轮检查工具权限，不额外持久化配置快照。AgentScope 和 Claude Code 按当前配置组装请求。Codex 续聊或分叉时沿用原会话的系统提示词。若 ReMe 工具定义与原会话不一致，或要为仍在内存中的空会话切换原生工具开关，请新建会话。

## 确认启动结果

在另一个终端运行 `reme help`。使用 `file_system` 时能看到 `shell` 和 `python`。换用 `default` 后，默认还会看到 `list_context` 和 `manage_agent`。如果设置了服务白名单，可见命令会更少。

- 想把同一项目的多个目录连起来，先[配置项目映射](./context.md)。
- 想确认哪一轮对话已经被处理，查看 [Context Agent 的任务与进度](./context_agent.md)。
- 命令不存在或查询为空时，按[排障指南](./troubleshooting.md)检查服务和授权。
