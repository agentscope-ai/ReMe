# 体验上下文

像平时一样和 Codex 或 Claude Code 聊天。接下来我们会在同一次对话里补充一条新消息，看看 ReMe 记下的结论有没有跟着变。

ReMe 会在后台读取你允许的目录里的新对话。你不用安装 Skill，也不用特意说“帮我记住”。

## 1. 终端一 · 配置模型 {#model}

[安装带 `core` 依赖的 ReMe](./installation.md#install)。如果文件服务仍在运行，先按 Ctrl+C 停止它。

**这里选的是用哪个模型整理对话。** 看看你的模型服务支持哪种接口，再选下面对应的[模型后端](./model_config.md)。模型要能调用工具。无论选哪一种，你都可以继续用 Codex 或 Claude Code 聊天。

在启动目录的 `.env` 中填写所选后端的三项配置。把示例值换成服务基础地址、模型名和密钥。第一行注释标明接口和下一步的启动命令。

::: code-group

```ini [Codex]
# OpenAI Responses · reme start
LLM_BASE_URL=https://example.com/v1
LLM_MODEL_NAME=your-model-name
LLM_API_KEY=your-api-key
```

```ini [AgentScope]
# OpenAI Chat Completions · reme start config=default_as
LLM_BASE_URL=https://example.com/v1
LLM_MODEL_NAME=your-model-name
LLM_API_KEY=your-api-key
```

```ini [Claude Code]
# Anthropic Messages · reme start config=default_cc
CC_LLM_BASE_URL=https://example.com
LLM_MODEL_NAME=your-model-name
CC_LLM_API_KEY=your-api-key
```

:::

基础地址无需附加 `/responses`、`/chat/completions` 或 `/v1/messages`。终端里已导出的同名变量优先。请勿提交密钥。

## 2. 终端一 · 选择会话来源并启动 {#start}

**选中的对话内容会发送给上一步配置的模型。** 默认同时读取 `~/.codex/sessions` 和 `~/.claude/projects` 里的新对话。第一次体验，建议只开启你要用的客户端。下面的单来源命令会关闭另一个客户端的采集任务。

**OpenClaw 和 Hermes 默认关闭。** 在下面选定的启动命令后加 `jobs.connector-harness.watch_openclaw.enabled=true` 开启 OpenClaw，加 `jobs.connector-harness.watch_hermes.enabled=true` 开启 Hermes。两个参数可以一起用。只想采集这两个来源时，见[会话采集示例](./connector.md#sqlite)。

按日志来源选一条命令。示例使用默认模型后端。使用 AgentScope 时，把开头的 `reme start` 换成 `reme start config=default_as`。使用 Claude Code 模型后端时，换成 `reme start config=default_cc`。保留其余参数。

::: code-group

```bash [只读 Codex 日志]
reme start jobs.connector-harness.watch_claude.enabled=false
```

```bash [只读 Claude Code 日志]
reme start jobs.connector-harness.watch_codex.enabled=false
```

```bash [两个默认目录]
reme start
```

```bash [两个自定义目录]
reme start \
  components.connector.connector-harness.local_codex.settings.root=/data/codex/sessions \
  components.connector.connector-harness.local_claude.settings.root=/data/claude/projects
```

:::

自定义目录要换成客户端写日志的绝对路径。只改一个目录时，另一个仍会启用。更换日志目录时请用新工作区，详见[会话采集](./connector.md#start)。

在原目录启动就能沿用 `.reme` 里的笔记。使用其他存储时，保留[相应的存储参数](./installation.md#storage)。

## 3. 讨论一个方案，查看第一份摘要 {#chat}

保持服务运行，在刚才选中的客户端里开一个新会话。首次启动默认从已有日志末尾读起。需要整理过去的对话时，见[导入历史记录](./connector.md#history)。

> 邮件发送超时后，我们计划把自动重试从一次增加到三次。请分析重复投递的风险，列出做决定前还要确认的事实。暂时不要改代码。

等助手回复结束。ReMe 默认每分钟检查一次日志，`auto_memory` 会判断是否需要更新会话摘要。模型处理和索引刷新也需要时间。在终端二查看最近更新的三份摘要。

```bash
reme list_context type=session limit=3
```

找到 `session.items` 中的这次讨论，记下 `harness` 和 `session_id`。看一下 `summary` 有没有把“三次重试”保留为**待评估的方案**。`path` 指向这次对话的记忆目录。

::: details 暂时没看到第一份摘要？
稍等再查。如果同时有很多会话，可以加 `page=2` 翻页。也可以查看整理任务的状态。

```bash
reme manage_agent action=list agent_name=auto_memory
```

`has_pending` 表示还有待处理的输入，`running` 表示任务正在执行。一直没有结果时，先[检查采集进度](./connector.md#check)，再看[服务日志](./troubleshooting.md#connection)里是否有模型调用错误。只有你有权读取且正文非空的摘要才会返回。
:::

## 4. 补充证据，核对同一次会话 {#check}

看到第一份摘要后，回到**同一个会话**，补充刚确认的事实和决定。

> 刚确认服务端在第一次请求时已经接收了邮件，客户端只是等待响应超时。我们决定暂时保留一次重试，等验证同一消息 ID 能否去重后再考虑增加次数。请帮我整理下一步的测试计划。

等本轮结束后，在终端二直接查询刚才那次会话。把 `codex` 和 `mail-42` 换成上一步返回的 `harness` 和 `session_id`。Claude Code 的来源名是 `claude_code`。这样即使同时有其他会话在更新，也能找到同一份摘要。

```bash
reme list_context type=session harness=codex session_id=mail-42
```

如果仍看到旧内容，请等采集和整理完成后再查。模型的措辞会有差异，重点核对这三处变化。

| 关注点 | 第一次讨论 | 补充证据后 |
| --- | --- | --- |
| 方案 | 评估是否增加到三次 | 暂时保留一次重试 |
| 依据 | 尚不清楚服务端是否接收 | 已确认服务端接收，重发可能重复投递 |
| 下一步 | 核对服务端记录 | 验证复用同一消息 ID 能否去重 |

## 会话更新了，项目摘要也会变吗？ {#scope}

本次练习只需验证会话摘要。[默认配置](../../reme/builtin/config/default.yaml)下，各个助手会分开判断何时开始整理。

| 范围 | 助手 | 何时可以开始 |
| --- | --- | --- |
| 会话 | `auto_memory` | 同一会话有 1 条完成的对话输入 |
| 项目 | `auto-project` | 同一已绑定项目积累 5 条输入，或最早一条已等 1 小时 |
| 全局 | `auto-dream` | 全局积累 5 条输入，或最早一条已等 1 小时 |

满足[处理条件](./inbox_scheduling.md)后，助手仍会判断是否值得更新。一小时是等待条件，实际写入和索引刷新还需要时间。

要查项目，先看看这次对话的工作目录绑定到了哪里。

```bash
reme manage_project action=list
```

如果没有匹配的目录（包括返回 `[]`），请先[绑定工作目录](./project_memory.md#bind)，后续讨论才能按项目整理。已有匹配目录时，把下面的 `mailer` 换成它对应的项目名。

```bash
reme list_context type=project project_name=mailer
```

之前[手写的项目摘要](./quick_start.md#summary)也会出现在这里。核对其中是否真的出现了新证据，再判断它有没有更新。更多检查方法见[整理进度](./project_memory.md#verify)。
