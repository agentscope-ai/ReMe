# Model configuration

You can work in Claude Code and let ReMe process the conversation with AgentScope. You can also chat in Codex and use a model with an Anthropic Messages endpoint. Choose your chat client and background model independently.

For [CLI](./integration.md), [MCP](./mcp.md) or [HTTP](./http_api.md) access to saved notes, use `reme start config=file_system`. The rest of this guide covers automatic updates.

## Match the command to the model API

Look at the final path in the provider’s request example. The model needs tool calling so the agent can read conversations and update notes.

| Request path | Background agent | Command |
| --- | --- | --- |
| `/responses` | [Codex](../../reme/builtin/config/default.yaml) | `reme start` |
| `/chat/completions` | [AgentScope](../../reme/builtin/config/backend/default_as.yaml) | `reme start config=default_as` |
| `/v1/messages` | [Claude Code](../../reme/builtin/config/backend/default_cc.yaml) | `reme start config=default_cc` |

## Set three values

Edit `.env` in the directory where you start ReMe. Choose one tab and replace the URL, model name and key. Keep any required prefix such as `/v1` but remove the endpoint suffix shown in the table.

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

**Switching to Claude Code?** Use the `CC_LLM_` variables for both the URL and key. All three presets share `LLM_MODEL_NAME`. `REME_API_TOKEN` authenticates clients to ReMe and cannot replace the model key.

## Verify an actual model call

1. By default, ReMe reads new conversations in `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the model. Confirm those directories or [choose other roots](./quick_start_context.md#start), then start the selected preset.
2. Start a fresh conversation. Tell the assistant to keep one retry for now and test for duplicates after a restart. Wait for the final reply.
3. Run the commands below in another terminal. Allow a minute for polling and more time for processing and indexing.

```bash
reme health_check
reme manage_agent action=list agent_name=auto_memory
reme list_context type=session limit=3
```

[`healthy`](../../reme/steps/system/health_check.py) confirms component startup only. Find the new session and check its `summary` for both the retry decision and the outstanding test. An agent may decide no update is needed. If you see nothing, check the following.

| Symptom | First check |
| --- | --- |
| Missing `manage_agent` | Check the preset and public job list |
| Model API returns 401 | Check the key name and any old shell exports |
| Model API returns 404 | Check for a duplicated URL suffix or unknown model |
| No new record | Check [capture roots](./connector.md), start time, agent state and model errors in terminal one |

## Model defaults and reasoning effort

All three presets use `qwen4-35b-a3b` with `xhigh` reasoning by default, including background memory tasks. Override these with `LLM_MODEL_NAME` and `REME_MODEL_EFFORT` respectively.

All three presets configure a 983,616-token context window. Codex triggers compaction at 600,000 total tokens and AgentScope at 60% of the window. Claude Code uses a 633,000-token compaction window, leaving about 600,000 tokens after its reserve. The provider determines the actual capacity.

Check that the model accepts these settings. If it rejects the effort level, set `REME_MODEL_EFFORT` to a supported value and restart. Stop the original service before switching backends and reuse the workspace and storage settings to keep your notes.
