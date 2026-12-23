# 模型配置

你可以在 Claude Code 里写代码，让 ReMe 用 AgentScope 整理对话。也可以在 Codex 里聊天，让支持 Anthropic Messages 的模型整理。**平时跟谁聊、后台用谁整理，可以分开选。**

只用 [CLI](./integration.md)、[MCP](./mcp.md) 或 [HTTP](./http_api.md) 操作已有记忆时，启动 `reme start config=file_system` 就够了。下面讲的是自动整理。

## 根据接口选启动命令

看模型服务给你的调用示例，尤其是请求地址最后一段。模型还需要支持工具调用，因为后台助手要读取对话和修改文件。

| 请求路径 | 后台助手 | 启动命令 |
| --- | --- | --- |
| `/responses` | [Codex](../../reme/builtin/config/default.yaml) | `reme start` |
| `/chat/completions` | [AgentScope](../../reme/builtin/config/backend/default_as.yaml) | `reme start config=default_as` |
| `/v1/messages` | [Claude Code](../../reme/builtin/config/backend/default_cc.yaml) | `reme start config=default_cc` |

## 填好三项配置

在启动 ReMe 的目录里编辑 `.env`，下面只选一组。把地址、模型名和密钥全部换成自己的。基础地址保留服务要求的前缀，例如 `/v1`，去掉上表那段请求路径。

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

**切换到 Claude Code 时**，地址和密钥都要换成 `CC_LLM_` 开头的变量。三种方式共用 `LLM_MODEL_NAME`。`REME_API_TOKEN` 是访问 ReMe 服务的令牌，不能代替模型密钥。

## 验证模型真的工作了

1. 默认会读取 `~/.codex/sessions` 和 `~/.claude/projects` 的新对话，并把选中的内容发给配置的模型。确认这些目录可以处理，或先[指定允许的目录](./quick_start_context.md#start)，再用上表的命令启动。
2. 在客户端开一次新对话，告诉助手“邮件服务先保留一次重试，下一步测试重启后会不会重复发信”。等它完整回复。
3. 在另一个终端运行下面的命令。首次检查可能要等一分钟，整理和更新索引还需要额外时间。

```bash
reme health_check
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

[`healthy`](../../reme/steps/system/health_check.py) 只能说明组件启动了。找到刚才那次会话，核对 `summary` 里是否写明“先重试一次”和“重启后还要测”。助手也可能判断无需更新，所以没看到摘要时，再检查以下几项。

| 现象 | 先检查什么 |
| --- | --- |
| 找不到 `manage_agent` | 核对启动预设和服务允许的命令 |
| 模型端报 401 | 核对密钥变量名和终端里已经导出的旧值 |
| 模型端报 404 | 看地址有没有重复拼接接口路径，模型名是否存在 |
| 一直没有新记录 | 检查[采集目录](./connector.md)、启动时间、助手状态和终端一里的调用错误 |

## 模型和思考强度的默认值

三种预设都默认使用 `qwen4-35b-a3b` 和 `xhigh` 思考强度，包括后台记忆任务。可用 `LLM_MODEL_NAME` 和 `REME_MODEL_EFFORT` 分别覆盖。

三种预设的上下文窗口都设为 983,616 tokens。Codex 在总量达到 600,000 tokens 时触发压缩，AgentScope 在使用 60% 窗口时触发，Claude Code 的压缩窗口设为 633,000 tokens，扣除预留量后约为 600,000。实际可用长度取决于模型服务。

换模型前先确认它能接受这些参数。若服务拒绝思考强度，按模型支持的取值设置 `REME_MODEL_EFFORT`，再重启。切换后台助手时先停止原服务，保留相同的工作区和存储设置，已有笔记才能继续使用。
