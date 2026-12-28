# 模型配置

聊天客户端和整理对话的模型可以分开选。例如，你用 Claude Code 写代码，ReMe 可以通过 AgentScope 整理这些对话。只[读写笔记或查已有摘要](./installation.md#start)时，无需配置模型。

## 根据接口选启动命令

看模型服务给你的调用示例，尤其是请求地址最后一段。模型还需要支持工具调用，因为后台助手要读取对话和修改文件。

| 请求路径 | 后台助手 | 启动命令 |
| --- | --- | --- |
| `/responses` | [Codex](../../reme/builtin/config/default.yaml) | `reme start` |
| `/chat/completions` | [AgentScope](../../reme/builtin/config/default_as.yaml) | `reme start config=default_as` |
| `/v1/messages` | [Claude Code](../../reme/builtin/config/default_cc.yaml) | `reme start config=default_cc` |

## 填好三项配置

在启动目录的 `.env` 里填写 `LLM_MODEL_NAME`，再按后端选择地址和密钥。地址要去掉上表的请求路径。[复制对应的配置模板](./quick_start_context.md#model)。

| 后端 | 基础地址 | 密钥 |
| --- | --- | --- |
| Codex、AgentScope | `LLM_BASE_URL`，例如 `https://example.com/v1` | `LLM_API_KEY` |
| Claude Code | `CC_LLM_BASE_URL`，例如 `https://example.com` | `CC_LLM_API_KEY` |

`REME_TOKEN` 用于连接 ReMe 服务。模型服务需要自己的密钥。

## 只给项目助手换模型 {#per-agent}

把下面的配置保存为 `project.yaml`。`default` 让会话和全局助手继续用 Codex。项目助手通过 `project_wrapper` 使用 AgentScope，再由 `project_llm` 指定模型。在 `.env` 里填写 `PROJECT_MODEL`、`PROJECT_LLM_API_KEY` 和 `PROJECT_LLM_BASE_URL`，原来的助手仍使用上面的默认模型配置。

```yaml
extends: default
components:
  as_llm:
    project_llm:
      backend: openai
      settings:
        model: ${PROJECT_MODEL:-project-model}
        credential:
          api_key: ${PROJECT_LLM_API_KEY:-}
          base_url: ${PROJECT_LLM_BASE_URL:-}

  agent_wrapper:
    project_wrapper:
      backend: agentscope
      refs:
        as_llm: project_llm

  context_agent:
    auto-project.auto-project:
      refs:
        agent_wrapper: project_wrapper
```

运行 `reme config check config=project.yaml` 检查引用关系，然后用 `reme start config=project.yaml` 启动。若所有助手都用 AgentScope，只想让项目助手换一个模型，将第一行改为 `extends: default_as`。多个 AgentScope 实例共用会话存储，`session_max_bytes` 必须一致。

## 验证模型真的工作了

1. 默认会读取 `~/.codex/sessions` 和 `~/.claude/projects` 的新对话，并把选中的内容发给配置的模型。确认这些目录可以处理，或先[指定允许的目录](./quick_start_context.md#start)，再用上表的命令启动。
2. 在客户端开一次新对话，告诉助手“邮件服务先保留一次重试，下一步测试重启后会不会重复发信”。等它完整回复。
3. 在另一个终端运行下面的命令。首次检查可能要等一分钟，整理和更新索引还需要额外时间。

```bash
reme health_check
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

[`"ready": true`](../../reme/app/steps/system/health_check.py) 只能说明组件启动了。找到刚才那次会话，核对 `summary` 里是否写明“先重试一次”和“重启后还要测”。助手也可能判断无需更新，所以没看到摘要时，再检查以下几项。

| 现象 | 先检查什么 |
| --- | --- |
| 找不到 `manage_agent` | 核对启动预设和服务允许的命令 |
| 模型端报 401 | 核对密钥变量名和终端里已经导出的旧值 |
| 模型端报 404 | 看地址有没有重复拼接接口路径，模型名是否存在 |
| 一直没有新记录 | 检查[采集目录](./connector.md)、启动时间、助手状态和[服务日志](./troubleshooting.md#connection)里的模型调用错误 |

## 模型和思考强度的默认值

三种预设都默认使用 `qwen4-35b-a3b` 和 `xhigh` 思考强度，包括后台记忆任务。可用 `LLM_MODEL_NAME` 和 `REME_MODEL_EFFORT` 分别覆盖。

三种预设的上下文窗口都设为 983,616 tokens。Codex 在总量达到 600,000 tokens 时触发压缩，AgentScope 在使用 60% 窗口时触发，Claude Code 的压缩窗口设为 633,000 tokens，扣除预留量后约为 600,000。实际可用长度取决于模型服务。

换模型前先确认它能接受这些参数。若服务拒绝思考强度，按模型支持的取值设置 `REME_MODEL_EFFORT`，再重启。切换后台助手时先停止原服务，保留相同的工作区和存储设置，已有笔记才能继续使用。
