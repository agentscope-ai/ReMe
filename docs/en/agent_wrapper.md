# AgentWrapper sessions and replies

An [AgentWrapper](../../app/src/components/agent_wrapper/base.py) fixes its role, tools and session isolation at initialization. `reply` returns a complete reply. `reply_stream` yields model events. Check which interface your integration consumes.

| Call | Event type | Final result |
| --- | --- | --- |
| [`app.stream`](./embedding.md#stream) | `JobChunk` | `done` carries a `Response` in `data` |
| `wrapper.reply_stream` | `AgentChunk` | `reply_end` carries an `AgentOutcome` in `chunk` |

## Choose a role and tools {#role}

Before each call, the framework binds each authorized Job, the caller’s identity and fixed arguments into a [BoundTool](../../app/src/core/agent_tools.py). The model sees only the arguments it can supply. Attempts to override fixed values fail. [ReMe](../../reme/core/tools/binding.py) customizes each tool through `Application.bind_agent_tool(tool)` to apply file permissions and handle host transfers. The framework checks the grant again before running the Job. Tools expire before the final reply event and on failure or cancellation.

To allow transfers, include `upload` or `download` in the wrapper’s `job_tools` and grant the wrapper a directory in the top-level ReMe configuration. Replace the path below with an existing absolute directory. `default` is the wrapper instance name. Omit the grant to keep transfers unavailable.

```yaml
transfer_dirs:
  default: /abs/path
```

Configure ordinary agents’ prompts and tools under `components.agent_wrapper.<name>.settings`. Omit `base_system_prompt` to use the localized default. A string replaces the entire default. This agent can only call the ReMe `version` tool.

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

The application that configures a Codex App Server owns it. To share the service among wrappers in one application, set their `refs.app_server` to the same instance name, such as `default`. Separate applications manage their own instances. ReMe still locks each workspace exclusively.

Set `cwd` to choose the working directory for native tools. It defaults to the workspace root. Relative paths start there, and absolute paths select a directory on the host.

### Background isolation {#isolation}

The [configuration compiler](../../reme/plugins/context/components/agent/configuration.py) uses `refs.agent_wrapper` to select a template for each [Context Agent](./context_agent.md#project-task) and creates `context_<name>`. It removes resume options, takes the agent’s [`system_prompt`](../../reme/plugins/context/components/agent/context.yaml) and `settings.job_tools`, and sets `isolated: true` and `native_tools: false`. Each batch uses a fresh, temporary session.

Codex omits project instructions, host skills, native memories and environment descriptions. If the configured `CODEX_HOME` contains `AGENTS.md` or `AGENTS.override.md`, the background process uses a separate `reme-context/` directory inside it. OAuth requires a separate login in that directory. Claude Code runs in bare mode, skipping `CLAUDE.md` and auto memory. Its SDK retains identity and billing markers. AgentScope omits runtime state reminders. Ordinary sessions keep their own settings.

For isolated AgentScope and Claude Code wrappers, use `reply` or `reply_stream` directly. These wrappers discard the session after each batch and reject `create_session`.

`reply`, `reply_stream` and `create_session` reject per-call prompt and tool overrides. Codex keeps the original system prompt when resuming or forking a session. Start a fresh session to verify changes.

## Resume a saved session {#session-owner}

A [saved session](../../app/src/core/agent_sessions.py) belongs to the application name, workspace path and caller subject that created it. Keep the session directory and its `.owners` records together across restarts. Resuming, forking or looking up a path fails if the record is missing or belongs to someone else.

Prefer the original wrapper when resuming. Codex wrappers that share a server start separate sessions by default. For a non-isolated wrapper, set `resume` to a session ID in the configuration or call. Codex checks the caller and saved tool declarations and keeps the original system prompt. Start a new session when changing roles or tools.

For AgentScope and Claude Code, resume or fork a session with the wrapper that created it. After a restart, use the same workspace and wrapper name. Give each standalone wrapper a distinct `name`.

Claude Code’s `continue_conversation` only considers sessions owned by the current wrapper and caller. If you set `CLAUDE_CONFIG_DIR` or `session_store`, keep the same storage location when resuming. Sharing a directory or mirror does not grant access to another wrapper’s sessions. Creating a session raises `FileExistsError` if the target ID already exists locally or in the mirror.

Clients sharing a service token have the same service identity. In a multi-user application, verify the signed-in user's access to the session and its resources before passing the ID to a wrapper. Keep this check on the server, including after a [WebSocket reconnect](./routes.md#caller).

## Read a reply {#reply}

Configure `output_schema` on `agent_wrapper` to set the default response format. To override it for one call, pass a JSON Schema dictionary or Pydantic model class as `output_schema` to `reply()` or `reply_stream()`. Pass `output_schema=None` to disable structured output for that call.

After session cleanup, the wrapper emits one `reply_end` with the final [`AgentOutcome`](../../app/src/schema/agent.py) in `chunk`. `reply_end.event` is `end`. The status must be `completed`, `failed`, `interrupted` or `waiting`. Both `status` and `session_id` must match the outcome. Read any error from `reply_end.chunk["error"]`.

`reply()` uses `collect_reply()` to add the ordered `events` list and return an `AgentReply`. Only the optional transport marker `DONE` may follow `reply_end`. If present, it stays in `events`. If you pass a callback to `collect_reply(stream, on_chunk)`, it runs after the event and any final outcome have been saved. Edits in the callback leave the collected reply unchanged.

When the provider reports token usage, `reply["usage"]` and `reply_end.chunk["usage"]` contain the counts for this call. `total_tokens` is the sum of `input_tokens` and `output_tokens`. Callers can aggregate the final counts across calls. If you close a stream early, only the `usage` events already received are available and their counts may be incomplete.

With a running wrapper, this helper calls the model once and preserves its events. For the final result alone, use `await wrapper.reply(query)`.

```python
from reme_app.schema.agent import collect_reply


async def ask(wrapper, query):
    reply = await collect_reply(wrapper.reply_stream(query))
    if reply["status"] == "completed":
        return reply["result"], reply["usage"]
    raise RuntimeError(reply["error"] or reply["status"])
```

This example requires completion. Handle `waiting` and `interrupted` separately in an interactive client.

### Codex

For Codex, `reply_end.status` is the final ReMe status. If the model returns invalid JSON for `output_schema`, it is `failed` even when `reply_end.metadata["native"]["payload"]["turn"]["status"]` is `completed`.

Codex stores each original notification once in `metadata.native`, even when it produces several stream chunks. Each `usage` event replaces the previous snapshot for that turn. Read the current turn’s counts from `chunk` and the original thread totals from `metadata.native.payload.tokenUsage.total`.

### Claude Code

If a Claude Code SDK message produces several chunks, only its first chunk carries the complete message in `metadata.native`. Read per-model usage, permission denials, deferred tool requests and the API error status from `reply["raw"]`.

Claude Code sends token counts as an object in the `chunk` field of each `usage` event. An explicit zero is preserved. If the final result reports neither input nor output tokens, `reply["usage"]` is `None` and there is no final `usage` event.

### AgentScope

When AgentScope reaches its iteration limit, ReMe reports one failure in `reply_end`. Read `reply_end.metadata["native"]["finished_reason"]` for the SDK reason.

Each AgentScope `usage` event reports one model call in `chunk` and preserves the original event in `metadata.native`. With `output_schema`, AgentScope makes one extra model call after a successful reply. Its result is in `reply["raw"]["structured_response"]`. A content filter on that call sets the final status to `failed`. The total in `reply["usage"]` includes both stages when both report usage.

Each named AgentScope wrapper saves and cleans up its own sessions within the workspace. Use the same wrapper name to resume a session after a restart. Each state file has a 256 MiB limit by default. Set the limit in bytes for each wrapper with `settings.session_max_bytes`, for example `components.agent_wrapper.default.settings.session_max_bytes`. If a save exceeds the limit, the turn reports a failure with the reply content and leaves the last saved state intact.
