# 体验上下文

像平时一样和 Codex 或 Claude Code 聊天。接下来我们会在同一次对话里补充一条新消息，看看 ReMe 记下的结论有没有跟着变。

ReMe 会在后台读取你允许的目录里的新对话。你不用安装 Skill，也不用特意说“帮我记住”。

## 1. 终端一 · 配置模型 {#model}

按[安装与启动](./installation.md#install)安装 ReMe，在同一目录打开两个终端并激活同一个 Python 环境。如果上一个文件服务仍在运行，先在终端一按 Ctrl+C 停止它。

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

## 2. 终端一 · 启动服务 {#start}

默认监听 `~/.codex/sessions` 和 `~/.claude/projects` 中的新消息。选中的会话内容会发送给配置的模型。确认允许处理这些目录后，选择一种方式启动。

下方以 Codex 为例。使用 AgentScope 时，将 `reme start` 换成 `reme start config=default_as`。使用 Claude Code 后端时，换成 `reme start config=default_cc`。

::: code-group

```bash [默认目录]
reme start
```

```bash [自定义目录]
reme start \
  components.connector.local_codex.root=/data/codex/sessions \
  components.connector.local_claude.root=/data/claude/projects
```

:::

使用自定义目录时，把示例路径换成客户端实际写入日志的绝对路径。只改一个来源时，另一个仍沿用原配置。详见[会话采集](./connector.md)。

**之前写的笔记在哪里？** 直接运行 `reme start` 默认使用启动目录下的 `.reme`。前两篇教程的 Local 示例使用 `.reme-shell-demo/mailer`，原笔记仍保存在那里。要沿用这些笔记，在同一目录启动并追加 `workspace_dir=.reme-shell-demo/mailer`。使用其他存储时，还需沿用[原来的存储参数](./installation.md#start)。

## 3. 和助手讨论一个方案 {#chat}

保持 ReMe 运行，打开 Codex 或 Claude Code。首次启动时，ReMe 默认从已有日志的末尾开始读取。可以继续自己的任务，也可以在新会话里试试下面的问题。

> 邮件发送超时后，我们计划把自动重试从一次增加到三次。请分析重复投递的风险，列出做决定前还要确认的事实。暂时不要改代码。

等助手完成回复。ReMe 默认每分钟检查一次日志，把新完成的对话交给 `auto_memory`，由它判断是否需要更新摘要。

在终端二查看最近更新的三份会话摘要。

```bash
reme list_context type=session limit=3
```

在 `session.items` 里找到刚才那次对话。先看 `summary`。你们只是讨论了“三次重试”，还没决定要改。摘要有没有把这点说清楚？

记下客户端名称 `harness` 和会话编号 `session_id`。下一步用这两个值找到同一次对话。`path` 是这次对话的记忆目录。

## 4. 补充证据，查看结论如何变化 {#check}

看到第一份摘要后，回到**同一个会话**，补充刚确认的事实和决定。

> 刚确认服务端在第一次请求时已经接收了邮件，客户端只是等待响应超时。我们决定暂时保留一次重试，等验证同一消息 ID 能否去重后再考虑增加次数。请帮我整理下一步的测试计划。

等本轮结束并完成采集后，在终端二再次运行 `reme list_context type=session limit=3`。按相同的 `harness` 和 `session_id` 找到更新后的摘要。模型措辞会有差异，可以对照这三点。

| 关注点 | 第一次讨论 | 补充证据后 |
| --- | --- | --- |
| 方案 | 评估是否增加到三次 | 暂时保留一次重试 |
| 依据 | 尚不清楚服务端是否接收 | 已确认服务端接收，重发可能重复投递 |
| 下一步 | 核对服务端记录 | 验证复用同一消息 ID 能否去重 |

::: details 暂时没看到摘要？
采集、模型处理和索引刷新都需要时间。稍后再查，或运行 `reme manage_agent action=list agent_name=auto_memory` 查看任务状态。如果一直没有结果，检查[会话日志目录](./connector.md)和终端一的模型调用日志。只有正文非空且有权读取的摘要才会返回。
:::

## 会话里已经记住了，项目里也有吗？ {#scope}

这次练习查的是一次会话。换个会话再问“重试几次”，你可能希望助手参考整个项目的决定。可以在终端二再查两项。

```bash
reme manage_agent action=list_projects
reme list_context type=project project_name=mailer
```

第一条看聊天时的工作目录归哪个项目。第二条看 `mailer` 有没有项目摘要，项目名请换成第一条返回的实际名字。两条结果可以不同。

- **没有绑定。** 你仍然可以[按会话查](./context.md#list-context)。想汇总接下来的讨论，先[绑定工作目录](./project_memory.md#bind)。
- **已绑定，摘要还没变。** 项目助手会等同一项目积累几轮输入，或等到约定时间。按[整理进度](./project_memory.md#verify)检查。
- **已经有摘要。** 如果你做过[手写摘要实验](./quick_start.md#summary)，读一遍内容，看看有没有这次对话新增的证据。单凭文件存在，无法判断是谁更新了它。

想让助手自己查记忆，继续看[接入你的 Agent](./quick_start_agent.md)。
