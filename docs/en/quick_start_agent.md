# Connect your agent

Ask Codex or Claude Code to save a project convention, then open a new session and have it read the original note from ReMe. You can start with an empty workspace.

This guide uses **Skill + CLI**. Your harness reads the `reme-cli` skill to learn how to use ReMe. The agent runs `reme` commands in its own terminal and the service reads and writes notes. The assistant uses its own model. You can leave model processing and session collection off in ReMe.

## 1. Terminal 1 · Install and start ReMe {#connect}

If your service is running, skip to [step 2](#cli). On a first run, [install ReMe](./installation.md#install), then run this command in terminal 1.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

Leave terminal 1 open. This uses the local workspace from [Explore memory](./quick_start.md). If you chose another storage backend, reuse its [original start command](./installation.md#start) when restarting.

## 2. Terminal 2 · Verify the CLI manually {#cli}

Open a second terminal, activate the same Python environment and go to the root of the project you want your assistant to open. Run these checks yourself.

```bash
command -v reme
reme health_check
```

The first command should print the path to `reme`. The second should return **`healthy`**. If either check fails, [troubleshoot the connection](#troubleshooting) first. Use terminal 2 to install the skill and launch your assistant.

## 3. Install the skill for your harness {#skill}

Choose your client. These commands copy the English `SKILL.md` from the installed ReMe package into the current project. `cp -n` preserves any existing file.

::: code-group

```bash [Codex]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.agents/skills/reme-cli
mkdir -p "$dest"
cp -n "$pkg/builtin/skills/reme-cli/SKILL.md" "$dest/SKILL.md"
head -n 4 "$dest/SKILL.md"
```

```bash [Claude Code]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.claude/skills/reme-cli
mkdir -p "$dest"
cp -n "$pkg/builtin/skills/reme-cli/SKILL.md" "$dest/SKILL.md"
head -n 4 "$dest/SKILL.md"
```

:::

Check the output for `name: reme-cli` and `description`. The project holds the skill instructions. The ReMe service stores the notes.

| Harness | Project skill directory | Launch in terminal 2 | Invoke in chat |
| --- | --- | --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | `.agents/skills/reme-cli/` | `codex` | Type `$` to select `reme-cli` or find it with `/skills` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `.claude/skills/reme-cli/` | `claude` | Type `/reme-cli` followed by the task |

For another harness that supports skills and terminal commands, save the [full skill](https://reme.agentscope.io/en/prompts/skills#skill/reme-cli/source) as `SKILL.md` in its skills directory. Keep the name and description at the top.

## 4. Verify ReMe in a conversation {#verify}

Launch your installed client from the project root. Select the skill as shown above and send this message.

### First conversation · Save a convention

> Use ReMe to remember this project convention. “Send a test email in staging before every release.” Save it to `remefs://project/mailer/release.md`. If the file exists, stop and tell me. After writing, read it back and show me the commands you ran.

Check the assistant’s tool calls for successful `reme` commands that write and read the note. If the file already exists, choose a fresh filename and use it in both conversations.

### New session · Read the original note

Keep ReMe running and start a fresh session in the same project. Select the skill again. This time, give the assistant only the path.

> Use ReMe to read `remefs://project/mailer/release.md`. What should we do before a release? Quote the note and give its source path. If you cannot find it, say so.

**The check passes** when you see the assistant read the note with `reme` and quote “Send a test email in staging before every release.” The path should match the first conversation.

To query automatic session summaries, start the service in [Explore context](./quick_start_context.md). Use the installed skill to ask your assistant to run `reme list_context type=session limit=3`.

::: details Finished Explore memory? Try a question across files
> Use ReMe to check `mon.md` and `tue.md` under `remefs://project/mailer/`. Which task appears twice? Give the original text, filenames and line numbers. Leave both files unchanged.

Line 2 of both notes reads `TODO trace message 42`.
:::

## Having trouble? {#troubleshooting}

| Symptom | First check |
| --- | --- |
| The client cannot find `reme-cli` | Check the project root, skills directory and `SKILL.md` file name. Start a fresh session in that project. |
| Your terminal finds `reme` but the assistant cannot | Ask it to run `command -v reme` and check which Python environment it inherited. |
| The command runs but cannot connect | Check access to the service. For a custom port, tell the assistant to include the actual port on every call, for example `port=2444`. |
| The service responds but the notes are missing | Verify the service launch directory, `workspace_dir` and permissions. Inside a container or remote terminal, `127.0.0.1` refers to that environment. |

## Connecting a different client

- For a terminal-capable assistant, use the [CLI](./integration.md). Ask it to run `reme health_check` and verify the service address.
- If the client offers an MCP server setting, [connect over MCP](./mcp.md) and ask it to list available tools.
- From an application, follow the [HTTP example](./http_api.md) to request a summary and inspect `success` and `answer`.

Keep the workspace when switching clients. For authenticated services, check [where to supply the token](./runtime.md#token).
