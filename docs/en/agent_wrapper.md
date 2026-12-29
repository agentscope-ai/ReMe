# AgentWrapper sessions and replies

An [AgentWrapper](../../app/src/components/agent_wrapper/base.py) fixes its role, tools and session isolation at initialization. `reply` returns a complete reply. `reply_stream` yields model events. Check which interface your integration consumes.

| Call | Event type | Final result |
| --- | --- | --- |
| [`app.stream`](./embedding.md#stream) | `JobChunk` | `done` carries a `Response` in `data` |
| `wrapper.reply_stream` | `AgentChunk` | `reply_end` carries an `AgentOutcome` in `chunk` |

## Choose a role and tools {#role}

Configure ordinary agents’ prompts and tools under `components.agent_wrapper.<name>.settings`. Omit `base_system_prompt` to use the localized default. A string replaces the entire default. Save the following as `reader.yaml`. It adds a wrapper named `reader` with access to just the ReMe `version` tool.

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

Validate the configuration, then check which file supplied the tool list. Neither command starts collectors or calls a model.

```bash
reme config check config=reader.yaml
reme config explain config=reader.yaml --path components.agent_wrapper.reader.settings.job_tools
```

Look for `"valid": true` in the first result and a `source` path ending in `reader.yaml` in the second. `reply`, `reply_stream` and `create_session` reject per-call changes to the prompt or tool list.

The application that configures a Codex App Server owns it. To share the service among wrappers in one application, set their `refs.app_server` to the same instance name, such as `default`. Separate applications manage their own instances. ReMe still locks each workspace exclusively.

Set `cwd` to choose the working directory for native tools. It defaults to the workspace root. Relative paths start there, and absolute paths select a directory on the host.

### Tool access during a turn {#grants}

Before each call, the framework binds each authorized Job, the caller’s identity and fixed arguments into a [BoundTool](../../app/src/core/agent_tools.py). The model sees only the arguments it can supply. Attempts to override fixed values fail. [ReMe](../../reme/core/tools/binding.py) customizes each tool through `Application.bind_agent_tool(tool)` to apply file permissions and handle host transfers. The framework checks the grant again before running the Job. Tools expire before the final reply event and on failure or cancellation.

To allow transfers, include `upload` or `download` in the wrapper’s `job_tools` and grant the wrapper a directory in the top-level ReMe configuration. Replace the path below with an existing absolute directory. `default` is the wrapper instance name. Omit the grant to keep transfers unavailable.

```yaml
transfer_dirs:
  reader: /abs/path
```

### Background isolation {#isolation}

The [configuration compiler](../../reme/plugins/context/components/agent/configuration.py) uses `refs.agent_wrapper` to select a template for each [Context Agent](./context_agent.md#project-task) and creates `context_<name>`. It removes resume options, takes the agent’s [`system_prompt`](../../reme/plugins/context/components/agent/context.yaml) and `settings.job_tools`, and sets `isolated: true` and `native_tools: false`. Each batch uses a fresh, temporary session.

| Backend | Behavior in isolation |
| --- | --- |
| Codex | Skips project instructions, host skills, native memories and environment descriptions. If `CODEX_HOME` contains `AGENTS.md` or `AGENTS.override.md`, the process uses its `reme-context/` subdirectory. OAuth requires a separate login there. |
| Claude Code | Runs in bare mode, skipping `CLAUDE.md` and auto memory. The SDK retains identity and billing markers. |
| AgentScope | Omits runtime state reminders. |

Isolated AgentScope and Claude Code wrappers reject `create_session`. Call `reply` or `reply_stream` directly. The wrapper discards the session at the end of the batch. Ordinary sessions keep their own settings.

## Resume a saved session {#session-owner}

A [saved session](../../app/src/core/agent_sessions.py) belongs to the application name, workspace path and caller subject that created it. Keep the session directory and its `.owners` records together across restarts. Resuming, forking or looking up a path fails if the record is missing or belongs to someone else.

Prefer the original wrapper when resuming. Codex wrappers that share a server start separate sessions by default. For a non-isolated wrapper, set `resume` to a session ID in the configuration or call. Codex checks the caller and saved tool declarations and keeps the original system prompt on resume and fork. Start a new session when changing roles or tools.

For AgentScope and Claude Code, resume or fork a session with the wrapper that created it. After a restart, use the same workspace and wrapper name. Give each standalone wrapper a distinct `name`.

Claude Code’s `continue_conversation` only considers sessions owned by the current wrapper and caller. If you set `CLAUDE_CONFIG_DIR` or `session_store`, keep the same storage location when resuming. Sharing a directory or mirror does not grant access to another wrapper’s sessions. Creating a session raises `FileExistsError` if the target ID already exists locally or in the mirror.

AgentScope limits each session state file to 256 MiB by default. Set `components.agent_wrapper.<name>.settings.session_max_bytes` in bytes. If a save exceeds the limit, the turn reports a failure with the reply content and keeps the last successful state on disk.

Clients sharing a service token have the same service identity. In a multi-user application, verify the signed-in user's access to the session and its resources before passing the ID to a wrapper. Keep this check on the server, including after a [WebSocket reconnect](./routes.md#caller).

## Read a reply {#reply}

Use `await wrapper.reply(query)` for a complete reply. The [AgentReply](../../app/src/schema/agent.py) includes the final status, text in `result`, `structured_output` and an ordered `events` list. To update a display as events arrive, pass an async callback to `collect_reply`. This function runs the request once.

```python
from reme_app.schema.agent import collect_reply


async def ask(wrapper, query, on_chunk=None):
    reply = await collect_reply(wrapper.reply_stream(query), on_chunk)
    if reply["status"] == "completed":
        return reply["result"], reply["usage"]
    raise RuntimeError(reply["error"] or reply["status"])
```

This example accepts only `completed`. Interactive clients should handle `waiting`, `interrupted` and `failed` separately. The collector stores events and the outcome before invoking the callback. Edits in the callback leave those copies intact. Keep the original `reply` to replay events with `async for chunk in replay_reply(reply)` without another model call.

Set `settings.output_schema` for a default response format. For one call to `reply` or `reply_stream`, pass a JSON Schema dictionary or a Pydantic model class as `output_schema`, or pass `None` to disable structured output for that call.

### Render the stream and count usage {#events}

- Append `delta` content within a text block. A `start` or `end` snapshot replaces the block. `None` leaves it unchanged and an empty string clears it.
- After session cleanup, the wrapper emits one `reply_end`. Its `event` is `end` and its `chunk` is the `AgentOutcome`. Both `status` and `session_id` must match the outcome. Read any error from `chunk["error"]`. Only one optional transport marker `DONE` may follow. The collector includes it in `events`.
- If the provider reports usage, `reply["usage"]` and `reply_end.chunk["usage"]` cover one call. `total_tokens` is the sum of input and output tokens. Add each turn’s final counts once. Closing a stream early may leave only partial `usage` events.

### Codex

For Codex, `reply_end.status` is the final ReMe status. If the model returns invalid JSON for `output_schema`, it is `failed` even when `reply_end.metadata["native"]["payload"]["turn"]["status"]` is `completed`.

Codex stores each original notification once in `metadata.native`, even when it produces several stream chunks. Each `usage` event replaces the previous snapshot for that turn. Read the current turn’s counts from `chunk` and the original thread totals from `metadata.native.payload.tokenUsage.total`.

### Claude Code

If a Claude Code SDK message produces several chunks, only its first chunk carries the complete message in `metadata.native`. Read per-model usage, permission denials, deferred tool requests and the API error status from `reply["raw"]`.

Claude Code sends token counts as an object in the `chunk` field of each `usage` event. An explicit zero is preserved. If the final result reports neither input nor output tokens, `reply["usage"]` is `None` and there is no final `usage` event.

### AgentScope

When AgentScope reaches its iteration limit, ReMe reports one failure in `reply_end`. Read `reply_end.metadata["native"]["finished_reason"]` for the SDK reason.

Each AgentScope `usage` event reports one model call in `chunk` and preserves the original event in `metadata.native`. With `output_schema`, AgentScope makes one extra model call after a successful reply. Its result is in `reply["raw"]["structured_response"]`. A content filter on that call sets the final status to `failed`. The total in `reply["usage"]` includes both stages when both report usage.
