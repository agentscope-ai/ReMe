# Explore context

Once ReMe is running, keep working in a supported harness such as Codex or Claude Code. ReMe reads new conversations from the directories you authorize and updates session summaries in the background. You can use it without installing a skill or asking your assistant to take notes.

## 1. Terminal 1 · Configure the model {#model}

[Install ReMe](./installation.md#install), open two terminals in the same directory and activate the same Python environment in both. If the previous file service is still running, stop it with Ctrl+C in terminal 1.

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

## 2. Terminal 1 · Start the service {#start}

By default, ReMe watches for new messages in `~/.codex/sessions` and `~/.claude/projects`. Selected content goes to your configured model. Confirm which directories you want to share, then choose one option.

The examples use Codex. For AgentScope, replace `reme start` with `reme start config=default_as`. For the Claude Code backend, use `reme start config=default_cc`.

::: code-group

```bash [Default directories]
reme start
```

```bash [Custom directories]
reme start \
  components.connector.local_codex.root=/data/codex/sessions \
  components.connector.local_claude.root=/data/claude/projects
```

:::

For custom directories, replace the examples with the absolute paths where your clients actually write logs. Overriding one source leaves the other unchanged. See [Session collection](./connector.md).

**Where are my notes?** By default, `reme start` uses `.reme` in the launch directory. The Local examples in the other guides keep notes in `.reme-shell-demo/mailer`. To reuse them, start from the same directory and append `workspace_dir=.reme-shell-demo/mailer`. For other backends, also keep your [storage options](./installation.md#start).

## 3. Discuss a proposal in your harness {#chat}

Keep ReMe running and open Codex or Claude Code. On first startup, ReMe starts at the end of existing logs by default. Continue your own work or try this prompt in a new session.

> We plan to increase automatic retries from one to three when sending email times out. Assess the risk of duplicate delivery and list the facts we need before deciding. Leave the code unchanged.

Wait for the assistant to finish. ReMe checks logs once a minute by default and sends completed turns to `auto_memory`, which decides whether to update the summary.

In terminal 2, check the three most recently updated session summaries.

```bash
reme list_context type=session limit=3
```

Find the conversation in `session.items` and note its `harness` and `session_id`. Read `summary` to see whether it treats three retries as **a proposal under review**. The `path` field points to the session’s memory directory.

## 4. Add evidence and compare the decision {#check}

Once you see the first summary, return to **the same conversation** and send this update.

> We confirmed that the server accepted the email on the first request. The client timed out waiting for the response. We decided to keep one retry until we test deduplication with the same message ID. Help me plan that test.

After the turn ends and ReMe collects it, run `reme list_context type=session limit=3` again in terminal 2. Match the same `harness` and `session_id`. The wording will vary. Look for these changes.

| What to check | First discussion | After the update |
| --- | --- | --- |
| Decision | Consider three retries | Keep one retry for now |
| Evidence | Server acceptance unknown | Server accepted the email, so resending risks duplicates |
| Next step | Check the server record | Test deduplication with the same message ID |

::: details No summary yet?
Allow time for collection, model processing and indexing. Retry shortly or run `reme manage_agent action=list agent_name=auto_memory` to check the task status. If results stay empty, verify the [session log directories](./connector.md) and check terminal 1 for model errors. Only readable, nonempty summaries appear in the results.
:::

## Did this also update the project? {#scope}

This exercise checked one conversation. In another session you might want the project-wide retry policy. Run these two checks in terminal two.

```bash
reme manage_agent action=list_projects
reme list_context type=project project_name=mailer
```

The first command shows directory bindings. The second reads the summary for `mailer`. Replace it with the actual project name from the first result. The two results can differ.

- **No binding.** You can still [query the session](./context.md#list-context). [Bind a working directory](./project_memory.md#bind) before the discussions you want to combine.
- **Bound, but no change.** The project agent can wait for more input or a time threshold. [Check project progress](./project_memory.md#verify).
- **Summary present.** If you [wrote one by hand](./quick_start.md#summary), look for the new evidence. The file’s existence alone cannot tell you who updated it.

To let your assistant look up memory, see [Connect your agent](./quick_start_agent.md).
