# Choose a preset

| Preset | Use it for | Source |
| --- | --- | --- |
| [file_system](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml) | An existing agent uses CLI or MCP tools | Files you write or import |
| [default](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml) | Session overviews, project memory and reminders | Inherits file operations and adds connectors and model processing |

`reme start` selects `default`. Use `config=file_system` explicitly for file operations alone.

## Try Context Agent with isolated inputs

By default, ReMe watches `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the configured model. Set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL_NAME` locally for an OpenAI-compatible endpoint. Keep credentials out of Git. Start from the repository root with two empty input directories.

```bash
python -m pip install ./rust -e ".[core]"
mkdir -p .reme-shell-demo/input/codex .reme-shell-demo/input/claude
export REME_CODEX_SESSIONS="$PWD/.reme-shell-demo/input/codex"
export REME_CLAUDE_PROJECTS="$PWD/.reme-shell-demo/input/claude"
reme start config=default workspace_dir=.reme-shell-demo/context
```

Empty inputs produce no memory. To enable collection, point the variables at approved log directories before startup and create a new session there. See [sessions and memory](./connector.md).

## Customize a preset

Create `mailer.yaml` in your working directory. Use `extends: default` to inherit the preset. Override individual mapping keys and supply full replacement lists. You can also set `workspace_dir=...` at startup and override nested keys with dotted arguments. This example listens on local port 2444.

```yaml
extends: default
service:
  host: 127.0.0.1
  port: 2444
```

Stop the old server and run `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context` from the same terminal. Check with `reme health_check port=2444` from another terminal. Other guides assume port 2333.

## Verify the active preset

Run `reme help` in a second terminal. With `file_system`, look for `shell` and `python`. With `default`, look for `list_context` and `manage_agent` as well. A service allowlist can narrow the visible commands.

- To connect multiple checkouts, [map their working directories](./context.md).
- To check processing progress, [inspect the Context Agent](./context_agent.md).
- For missing commands or empty results, [check the service and permissions](./troubleshooting.md).
