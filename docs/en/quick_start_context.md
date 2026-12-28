# Explore context

Once ReMe is running, keep working in a supported harness such as Codex or Claude Code. ReMe reads new conversations from the directories you authorize and updates session summaries in the background. You can use it without installing a skill or asking your assistant to take notes.

## 1. Terminal 1 · Configure the model {#model}

[Install ReMe with the `core` extras](./installation.md#install). If the file service is running, stop it with Ctrl+C.

Choose a [model backend](./model_config.md) that matches your provider’s API. The model must support tool calling. All three backends can process sessions from both Codex and Claude Code, so you can keep using your usual client.

In the directory where you start ReMe, update the three entries in `.env` with your base URL, model name and API key. The comment shows the API and the command for the next step.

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

Leave `/responses`, `/chat/completions` or `/v1/messages` off the base URL. Shell variables take precedence over `.env`. Keep keys out of version control.

## 2. Terminal 1 · Choose session sources and start ReMe {#start}

**Selected conversation content goes to the model you configured.** By default, ReMe reads new conversations in both `~/.codex/sessions` and `~/.claude/projects`. For a first run, consider enabling just the client you plan to use. Each single-source command disables collection from the other client.

**OpenClaw and Hermes are off by default.** Append `jobs.connector-harness.watch_openclaw.enabled=true` for OpenClaw or `jobs.connector-harness.watch_hermes.enabled=true` for Hermes to the startup command you choose below. You can use both flags together. To collect only these two sources, see the [capture examples](./connector.md#sqlite).

Pick one command by log source. These examples use the default model backend. For AgentScope, replace the initial `reme start` with `reme start config=default_as`. For the Claude Code backend, use `reme start config=default_cc`. Keep the remaining options.

::: code-group

```bash [Codex logs only]
reme start jobs.connector-harness.watch_claude.enabled=false
```

```bash [Claude Code logs only]
reme start jobs.connector-harness.watch_codex.enabled=false
```

```bash [Both default directories]
reme start
```

```bash [Two custom directories]
reme start \
  components.connector.connector-harness.local_codex.settings.root=/data/codex/sessions \
  components.connector.connector-harness.local_claude.settings.root=/data/claude/projects
```

:::

For custom directories, use the absolute paths where the clients write logs. Changing one path leaves the other source enabled. Choose a fresh workspace when switching log directories. See [Session collection](./connector.md#start).

Start in the same directory to reuse the notes in `.reme`. For other backends, keep your [storage options](./installation.md#storage).

## 3. Discuss a proposal and read the first summary {#chat}

Leave the service running and open a new conversation in the client you selected. The first run starts at the end of existing logs by default. To process earlier conversations, see [Import session history](./connector.md#history).

> We plan to increase automatic retries from one to three when sending email times out. Assess the risk of duplicate delivery and list the facts we need before deciding. Leave the code unchanged.

Wait for the assistant to finish. ReMe checks logs once a minute by default. The `auto_memory` agent decides whether to update the session summary. Model processing and indexing also take time. In terminal 2, list the three most recently updated summaries.

```bash
reme list_context type=session limit=3
```

Find the discussion in `session.items` and save its `harness` and `session_id`. Check whether `summary` describes three retries as **a proposal under review**. The `path` field points to the session’s memory directory.

::: details No first summary yet?
Wait a little and retry. If several sessions are active, add `page=2` to see more results. You can also check the agent’s status.

```bash
reme manage_agent action=list agent_name=auto_memory
```

The `has_pending` field indicates waiting input and `running` indicates an active task. If results stay empty, [check session collection](./connector.md#check) and look for model errors in the [service log](./troubleshooting.md#connection). Only accessible summaries with a nonempty body appear in the results.
:::

## 4. Add evidence and check the same session {#check}

Once you see the first summary, return to **the same conversation** and send this update.

> We confirmed that the server accepted the email on the first request. The client timed out waiting for the response. We decided to keep one retry until we test deduplication with the same message ID. Help me plan that test.

After the turn ends, query that session directly in terminal 2. Replace `codex` and `mail-42` with the `harness` and `session_id` from step 3. Claude Code uses `claude_code`. These filters keep you on the same conversation even as other summaries change.

```bash
reme list_context type=session harness=codex session_id=mail-42
```

If you still see the previous text, retry once collection and processing finish. The wording can vary. Check for three changes.

| What to check | First discussion | After the update |
| --- | --- | --- |
| Decision | Consider three retries | Keep one retry for now |
| Evidence | Server acceptance unknown | Server accepted the email, so resending risks duplicates |
| Next step | Check the server record | Test deduplication with the same message ID |

## Does the project summary change too? {#scope}

This exercise checks the session summary. Under the [default configuration](../../reme/builtin/config/default.yaml), the agents process input independently.

| Scope | Agent | When processing can start |
| --- | --- | --- |
| Session | `auto_memory` | One completed turn from that session |
| Project | `auto-project` | Five inputs for the same bound project, or its oldest input has waited one hour |
| Global | `auto-dream` | Five inputs across sessions, or the oldest input has waited one hour |

Once the [scheduling conditions](./inbox_scheduling.md) are met, the agent still decides whether an update is useful. The one-hour threshold applies to waiting input. Processing and indexing take additional time.

To check a project, first find the binding for your conversation’s working directory.

```bash
reme manage_project action=list
```

If there is no matching directory, including an empty result of `[]`, [bind the working directory](./project_memory.md#bind) for future discussions. If you find a match, replace `mailer` below with its project name.

```bash
reme list_context type=project project_name=mailer
```

A [summary you wrote by hand](./quick_start.md#summary) can already appear here. Look for new evidence in the text to tell whether it changed. For more checks, see [Project progress](./project_memory.md#verify).
