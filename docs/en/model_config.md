# Model configuration

Choose the chat client and the model that organizes conversations independently. You can code in Claude Code and use AgentScope for background processing. [File operations and saved summaries](./installation.md#start) work without a model.

## Match the command to the model API

Look at the final path in the provider’s request example. The model needs tool calling so the agent can read conversations and update notes.

| Request path | Background agent | Command |
| --- | --- | --- |
| `/responses` | [Codex](../../reme/builtin/config/default.yaml) | `reme start` |
| `/chat/completions` | [AgentScope](../../reme/builtin/config/default_as.yaml) | `reme start config=default_as` |
| `/v1/messages` | [Claude Code](../../reme/builtin/config/default_cc.yaml) | `reme start config=default_cc` |

## Set three values

Set `LLM_MODEL_NAME` in the launch directory’s `.env`, then choose the base URL and key below. Remove the request path shown above. [Copy a complete template](./quick_start_context.md#model).

| Backend | Base URL | Key |
| --- | --- | --- |
| Codex or AgentScope | `LLM_BASE_URL`, such as `https://example.com/v1` | `LLM_API_KEY` |
| Claude Code | `CC_LLM_BASE_URL`, such as `https://example.com` | `CC_LLM_API_KEY` |

`REME_TOKEN` authenticates a ReMe client. Your model provider needs its own key.

## Give the project agent its own model {#per-agent}

Save this as `project.yaml`. With `default`, the session and global agents keep using Codex. The project agent uses AgentScope through `project_wrapper`, which selects `project_llm`. Set `PROJECT_MODEL`, `PROJECT_LLM_API_KEY` and `PROJECT_LLM_BASE_URL` in `.env` alongside the default model credentials above.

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
    auto_project:
      refs:
        agent_wrapper: project_wrapper
```

Run `reme config check config=project.yaml` to check the bindings, then `reme start config=project.yaml`. To run all agents on AgentScope with a separate project model, change the first line to `extends: default_as`.

## Verify the project model {#verify}

First confirm the [approved log directories](./connector.md#start). This example changes only the project agent. A session summary alone cannot validate its model.

1. From the launch directory, check `source` for both the backend and model. Each should point to `project.yaml`. Then check service readiness. The configuration commands read files on disk. Restart after edits.
2. Complete a conversation in a [bound directory](./project_memory.md#verify) and wait for that project to [qualify for processing](./inbox_scheduling.md#check).
3. Check the model name and call time in the provider’s logs, then inspect `project.items`. The agent may decide to keep the summary unchanged.

```bash
reme config explain config=project.yaml --path components.agent_wrapper.project_wrapper.backend
reme config explain config=project.yaml --path components.as_llm.project_llm.settings.model
reme health_check
reme manage_agent action=list agent_name=auto_project
reme list_context type=project project_name=mailer
```

[`"ready": true`](../../app/src/steps/system/health_check.py) confirms component startup. For a first conversation with the default model, follow the [session exercise](./quick_start_context.md#chat).

| Symptom | First check |
| --- | --- |
| Missing `manage_agent` | Check the preset and public job list |
| Model API returns 401 | Check the key name and any old shell exports |
| Model API returns 404 | Check for a duplicated URL suffix or unknown model |
| No new record | Check [capture roots](./connector.md), start time, agent state and model errors in the [service log](./troubleshooting.md#connection) |

## Model defaults and reasoning effort

All three presets use `qwen4-35b-a3b` with `xhigh` reasoning by default, including background memory tasks. Override these with `LLM_MODEL_NAME` and `REME_MODEL_EFFORT` respectively.

All three presets configure a 983,616-token context window. Codex triggers compaction at 600,000 total tokens and AgentScope at 60% of the window. Claude Code uses a 633,000-token compaction window, leaving about 600,000 tokens after its reserve. The provider determines the actual capacity.

Check that the model accepts these settings. If it rejects the effort level, set `REME_MODEL_EFFORT` to a supported value and restart. Stop the original service before switching backends and reuse the workspace and storage settings to keep your notes.
