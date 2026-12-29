# AgentWrapper 会话与回复

[AgentWrapper](../../app/src/components/agent_wrapper/base.py) 在初始化时确定角色、工具和会话隔离方式。`reply` 返回一次完整回复，`reply_stream` 逐条返回模型事件。开发模型集成时，先确认调用对象。

| 调用对象 | 流的类型 | 最终结果 |
| --- | --- | --- |
| [`app.stream`](./embedding.md#stream) | `JobChunk` | `done` 的 `data` 是 `Response` |
| `wrapper.reply_stream` | `AgentChunk` | `reply_end` 的 `chunk` 是 `AgentOutcome` |

## 选择角色和工具 {#role}

每次调用前，框架把每个获准的 Job、调用者身份和固定参数绑定为一个 [BoundTool](../../app/src/core/agent_tools.py)。模型只看到可填写的参数，不能覆盖固定值。[ReMe](../../reme/core/tools/binding.py) 通过 `Application.bind_agent_tool(tool)` 定制文件权限和本机传输。框架在执行 Job 前再次核对授权，在发出回复结束事件前撤销授权。调用取消或失败时，工具也会失效。

要启用传输，在 Wrapper 的 `job_tools` 中列出 `upload` 或 `download`，并在 ReMe 顶层配置中给对应实例授权目录。把下面的路径换成已存在的绝对目录。`default` 是 Wrapper 的实例名，未授权时无法使用传输工具。

```yaml
transfer_dirs:
  default: /abs/path
```

在 `components.agent_wrapper.<名称>.settings` 中配置普通 Agent 的提示词和工具。省略 `base_system_prompt` 时，Wrapper 使用内置的多语言基础提示词。指定字符串会完整替换默认内容。下面的 Agent 只能调用 ReMe 的 `version` 工具。

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: codex
      refs:
        app_server: default
      settings:
        model: ${LLM_MODEL_NAME:-qwen4-35b-a3b}
        base_system_prompt: Report the service version in one sentence.
        job_tools:
          - version
        native_tools: false
```

Codex App Server 由配置它的 `Application` 管理。要让同一应用中的多个 Wrapper 共享服务，把它们的 `refs.app_server` 设为同一个实例名，例如 `default`。不同应用各自管理实例，ReMe 工作区仍受独占锁保护。

用 `cwd` 指定原生工具的工作目录，默认为工作区根目录。相对路径从这里算起，绝对路径指向宿主机目录。

### 后台助手如何隔离 {#isolation}

[配置编译器](../../reme/plugins/context/components/agent/configuration.py)按 `refs.agent_wrapper` 选模板，为每个 [Context Agent](./context_agent.md#project-task) 创建 `context_<名称>`。它移除会话恢复选项，使用该助手的 [`system_prompt`](../../reme/plugins/context/components/agent/context.yaml) 和 `settings.job_tools`，并设置 `isolated: true`、`native_tools: false`。每批使用一次性会话。

Codex 不注入项目指令、宿主技能、原生记忆或环境说明。如果配置的 `CODEX_HOME` 有 `AGENTS.md` 或 `AGENTS.override.md`，后台进程使用其下独立的 `reme-context/` 目录。使用 OAuth 时，该目录需要独立登录。Claude Code 使用精简模式，跳过 `CLAUDE.md` 和自动记忆，保留 SDK 的身份与计费标记。AgentScope 关闭运行状态提醒。普通会话沿用自己的配置。

在隔离模式下，AgentScope 和 Claude Code 每批结束后都不保存会话，因此会拒绝 `create_session`。请直接调用 `reply` 或 `reply_stream`。

`reply`、`reply_stream` 和 `create_session` 不接受临时覆盖提示词和工具。Codex 续聊或复制会话时沿用原系统提示词，改配置后请新开会话验证。

## 继续已有会话 {#session-owner}

[会话归属](../../app/src/core/agent_sessions.py)由创建时的应用名、工作区路径和调用者身份共同确定。重启时要同时保留会话目录和其中的 `.owners` 记录。记录缺失或归属不符时，续聊、分叉和查询会话路径都会失败。

建议用原 Wrapper 续聊。两个普通 Codex Wrapper 共用服务时，默认各自新建会话。只有在配置或调用时指定 `resume` 才会接续已有会话。Codex 会核对调用者和已保存的工具声明，沿用原会话的系统提示词。更换角色或工具集时，请开启新会话。

AgentScope 和 Claude Code 的会话归创建它的 Wrapper 管理。续聊或分叉时复用同一个 Wrapper，重启后使用同一工作区和配置名。独立创建多个 Wrapper 时，请分别指定不同的 `name`。

Claude Code 的 `continue_conversation` 只查找当前 Wrapper 和调用者自己的会话。设置了 `CLAUDE_CONFIG_DIR` 或 `session_store` 时，恢复会话要沿用原存储位置。即使多个 Wrapper 指向相同目录或镜像，也不能互相续聊。新建时若目标 ID 已存在于本地或镜像中，调用会报 `FileExistsError`。

多个客户端共用服务令牌时，框架识别到的是同一个服务身份。多人应用要在服务端确认登录用户有权访问目标会话和资源，再把会话 ID 交给 Wrapper。[WebSocket 重连](./routes.md#caller)后也要重新核对。

## 读取回复 {#reply}

在 `agent_wrapper` 中用 `output_schema` 指定默认输出格式。调用 `reply()` 或 `reply_stream()` 时，可将 `output_schema` 设为 JSON Schema 字典或 Pydantic 模型类，也可用 `output_schema=None` 关闭结构化输出。传入的值只影响本次调用。

会话收尾后，后端将最终结果 [`AgentOutcome`](../../app/src/schema/agent.py) 放入 `reply_end.chunk`，只发送一次 `reply_end`。`reply_end.event` 为 `end`，状态只能是 `completed`、`failed`、`interrupted` 或 `waiting`。事件的 `status` 和 `session_id` 必须与最终结果一致。错误信息见 `reply_end.chunk["error"]`。

`reply()` 通过 `collect_reply()` 按顺序收集 `events`，将结果和事件一起作为 `AgentReply` 返回。`reply_end` 之后只允许出现一次可选的传输结束标记 `DONE`。收到这个标记时，收集器会把它保存在 `events` 中。使用 `collect_reply(stream, on_chunk)` 时，收集器先保存事件和最终结果，再调用回调。回调中对事件的修改不会改变已收集的内容。

模型上报用量时，`reply["usage"]` 和 `reply_end.chunk["usage"]` 返回本次调用的用量，`total_tokens` 等于 `input_tokens` 加上 `output_tokens`。跨调用统计由业务方按需汇总。若提前关闭流，只能从已收到的 `usage` 事件中读取用量，可能缺少部分数据。

已有运行中的 Wrapper 时，下面的函数调用模型一次并保留事件。只处理最终结果时，直接用 `await wrapper.reply(query)`。

```python
from reme_app.schema.agent import collect_reply


async def ask(wrapper, query):
    reply = await collect_reply(wrapper.reply_stream(query))
    if reply["status"] == "completed":
        return reply["result"], reply["usage"]
    raise RuntimeError(reply["error"] or reply["status"])
```

示例只接受已完成的结果。需要等待工具确认或允许用户打断时，分别处理 `waiting` 和 `interrupted`。

### Codex

Codex 的最终结果以 `reply_end.status` 为准。设置 `output_schema` 后，如果模型返回的 JSON 无效，即使 `reply_end.metadata["native"]["payload"]["turn"]["status"]` 为 `completed`，最终状态也会是 `failed`。

一条 Codex 通知即使拆成多个片段，也只在 `metadata.native` 中保存一次原始数据。每次收到 `usage` 事件时，`chunk` 表示本轮截至目前的用量。用最新值替换上一次的值，避免重复累加。会话累计用量见 `metadata.native.payload.tokenUsage.total`。

### Claude Code

一条 Claude Code 消息拆成多个片段时，只有第一个片段的 `metadata.native` 保存完整的原始消息。分模型用量、权限拒绝记录、待处理的工具请求和 API 错误码可从 `reply["raw"]` 读取。

Claude Code 的 `usage` 事件在 `chunk` 字段中返回用量对象，保留明确上报的零值。如果最终结果中输入和输出的 token 数都未上报，`reply["usage"]` 为 `None`，也不会发送最终的 `usage` 事件。

### AgentScope

AgentScope 达到迭代上限时，ReMe 在 `reply_end` 中报告一次失败。SDK 的结束原因见 `reply_end.metadata["native"]["finished_reason"]`。

AgentScope 的 `usage` 事件用 `chunk` 记录单次模型调用的用量，`metadata.native` 保留原始事件。设置 `output_schema` 后，AgentScope 会在回复成功后额外调用一次模型，结果保存在 `reply["raw"]["structured_response"]` 中。如果这次调用被内容过滤，最终状态为 `failed`。两个阶段都返回用量时，`reply["usage"]` 包含两者的总和。

同一工作区内，每个 AgentScope Wrapper 按配置名独立保存和清理会话。重启后使用同名 Wrapper 恢复会话。每个会话状态文件默认最多 256 MiB。可在各自的 `settings.session_max_bytes` 中设置字节数，例如 `components.agent_wrapper.default.settings.session_max_bytes`。保存超限时，本轮返回失败并保留回复内容，磁盘上一次成功保存的状态保持不变。
