# Connect your agent

We recommend **Skill + CLI**. Keep the ReMe service running and [install the `reme-cli` skill](#skill) in your agent’s harness. The skill shows your agent how to run `reme` commands through Bash or another terminal tool to read and write notes and look up context.

Test the connection in two sessions. Ask your agent to save a project convention, then open a new session and have it read the original note. You can start with an empty workspace. The agent uses its own model, so you can leave model processing and session capture off in ReMe.

## 1. Terminal 1 · Install and start ReMe {#connect}

If your service is running, skip to [step 2](#cli). On a first run, [install ReMe](./installation.md), then run this command in terminal 1.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

Leave terminal 1 open. This uses the local workspace from [Explore memory](./quick_start.md). If you chose another storage backend, reuse its [original start command](./installation.md#start) when restarting.

## 2. Terminal 2 · Verify the CLI manually {#cli}

In terminal 2, activate the environment where you installed ReMe. For Codex CLI or Claude Code, then go to the root of the project where the agent will work.

```bash
command -v reme
reme version
reme health_check
```

Note the absolute path to `reme`. Check that the server version is `0.5` or later and the health check returns `healthy`. If they differ, [troubleshoot the connection](#troubleshooting) first.

## 3. Install the `reme-cli` skill {#skill}

All three clients use the [same English skill](https://reme.agentscope.io/en/prompts/skills#skill/reme-cli/source). Choose your client’s tab and run the commands in terminal 2. To hand work between two clients, install the skill in each.

::: details Running QwenPaw and ReMe in separate Python environments?
Keep QwenPaw’s own dependencies intact. Run the commands below in the ReMe environment so `python` locates the **ReMe 5** skill. If `qwenpaw` is unavailable there, replace both occurrences with the absolute path to its executable in the QwenPaw environment. Replace `default` with the target agent ID. Give the agent the absolute path to `reme` from step 2 and check that its terminal can reach the same service.
:::

| Harness (official setup guide) | How to install `reme-cli` |
| --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | Save the file at `.agents/skills/reme-cli/SKILL.md` relative to the project root. |
| [Claude Code](https://code.claude.com/docs/en/skills) | Save the file at `.claude/skills/reme-cli/SKILL.md` relative to the project root. |
| [QwenPaw](https://qwenpaw.agentscope.io/docs/skills/?lang=en) | Run `qwenpaw skills install` to install and enable the skill in the target agent’s workspace. |

::: code-group

```bash [Codex CLI]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.agents/skills/reme-cli
mkdir -p "$dest"
if [ ! -e "$dest/SKILL.md" ]; then
  cp -n "$pkg/builtin/skills/reme-cli/SKILL.md" "$dest/SKILL.md"
fi
cmp "$dest/SKILL.md" "$pkg/builtin/skills/reme-cli/SKILL.md" && head -n 4 "$dest/SKILL.md"
```

```bash [Claude Code]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.claude/skills/reme-cli
mkdir -p "$dest"
if [ ! -e "$dest/SKILL.md" ]; then
  cp -n "$pkg/builtin/skills/reme-cli/SKILL.md" "$dest/SKILL.md"
fi
cmp "$dest/SKILL.md" "$pkg/builtin/skills/reme-cli/SKILL.md" && head -n 4 "$dest/SKILL.md"
```

```bash [QwenPaw]
agent_id=default
pkg=$(python -c 'import reme; print(reme.__path__[0])')
qwenpaw skills install "$pkg/builtin/skills/reme-cli" --agent-id "$agent_id"
qwenpaw skills list --agent-id "$agent_id" --status enabled
```

:::

For Codex CLI and Claude Code, the scripts create only missing files. Once `cmp` confirms that the files match, you should see the header with `name: reme-cli` and `description`. If the files differ, review the differences and preserve your customizations when updating the project’s `SKILL.md`. For QwenPaw, check that `reme-cli` appears in the enabled list.

## 4. Verify ReMe in a conversation {#verify}

Run `codex` and type `$` to select `reme-cli`, or run `claude` and type `/reme-cli`. In the QwenPaw console, select the agent where you installed the skill and start a new chat.

Ask your agent to use `reme-cli` to run `reme health_check` in its terminal. Once it returns `healthy`, try writing and reading a note.

### First conversation · Save a convention

> Use ReMe to remember this project convention. “Send a test email in staging before every release.” Save it to `remefs://project/mailer/release.md`. If the file exists, stop and tell me. After writing, read it back and show me the commands you ran.

Check the assistant’s tool calls for successful `reme` commands that write and read the note. If the file already exists, choose a fresh filename and use it in both conversations.

### New session · Read the original note

Keep ReMe running and start a fresh session with the same agent. This time, give the assistant only the path.

> Use ReMe to read `remefs://project/mailer/release.md`. What should we do before a release? Quote the note and give its source path. If you cannot find it, say so.

**The check passes** when you see the assistant read the note with `reme` and quote “Send a test email in staging before every release.” The path should match the first conversation.

You can also check the saved text directly in terminal 2.

```bash
reme shell cmd="cat remefs://project/mailer/release.md"
```

## Hand the email investigation to another client {#handoff}

If you finished [Explore memory](./quick_start.md#summary), the project already contains a decision. Imagine you used Codex to investigate the duplicate email and now want Claude Code to take over. Keep the same ReMe service running, [install the skill](#skill) in the second client and open a new session. If you only use one client, a fresh session works too.

> Use ReMe to read the mailer project summary. Should we increase the retry limit to three? Follow the link in the summary and quote the evidence and file path. What do we still need to verify? Leave the files unchanged.

Check that the agent ran `reme list_context type=project project_name=mailer` and read `remefs://project/mailer/tue.md`. It should explain that the server accepted the email before the timeout, that the limit stays at one retry, and that deduplication with the same ID remains untested.

To let ReMe maintain summaries of new conversations, continue with [Explore context](./quick_start_context.md).

## Having trouble? {#troubleshooting}

| Symptom | First check |
| --- | --- |
| The client cannot find `reme-cli` | Check the `SKILL.md` path in your project. For QwenPaw, check that the current agent has the skill enabled. Start a fresh session. |
| Your terminal finds `reme` but the assistant cannot | Ask it to run `command -v reme` and check which Python environment it inherited. |
| The command runs but cannot connect | Check access to the service. For a custom port, tell the assistant to include the actual port on every call, for example `port=2444`. |
| The service responds but the notes are missing | Verify the service launch directory, `workspace_dir` and permissions. Inside a container or remote terminal, `127.0.0.1` refers to that environment. |

## Connecting a different client

- For a terminal-capable assistant, use the [CLI](./integration.md). Ask it to run `reme health_check` and verify the service address.
- If the client offers an MCP server setting, [connect over MCP](./mcp.md) and ask it to list available tools.
- From an application, follow the [HTTP example](./http_api.md) to request a summary and inspect `success` and `answer`.

Keep the workspace when switching clients. For authenticated services, check [where to supply the token](./runtime.md#token).
