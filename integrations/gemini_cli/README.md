# ReMe for Gemini CLI

The extension searches ReMe before an agent turn and records completed user and assistant
turns. ReMe stores the durable Markdown memory. The extension also exposes ReMe's MCP tools.

## Install

Use a Gemini CLI build with extension hooks and put Python 3.11+ on its PATH as `python3`.
Install `reme-ai` in that Python environment. The stdio bridge uses `fastmcp>=4.1.4,<5`.

Start ReMe in one terminal with an isolated memory workspace:

~~~bash
reme start workspace_dir=/absolute/path/to/workspace service.backend=http
~~~

In another terminal, install the extension from this checkout and restart Gemini CLI:

~~~bash
gemini extensions install /absolute/path/to/ReMe/integrations/gemini_cli/reme
~~~

For development, use `gemini extensions link` with the same path. Use `gemini extensions list`
to confirm installation and `/hooks panel` in Gemini CLI to review the hooks.

## Settings and delivery

Copy [config.example.json](./reme/config.example.json) to `~/.gemini/reme/config.json`
to customize the connection or disable `auto_recall` or `auto_memory`. When `GEMINI_CLI_HOME`
is set, the settings live under `$GEMINI_CLI_HOME/.gemini/reme/`. The default MCP address
is `http://127.0.0.1:2333/mcp`. Set `api_url` for the HTTP Job API if a custom MCP URL
does not end in `/mcp`. Restart Gemini CLI to reconnect the bridge after an address change.

`BeforeAgent` returns recall as bounded historical context. `AfterAgent` saves the
original prompt and final response to a private local retry queue before starting
delivery. The extension batches five completed turns by default. Session start retries
pending turns, and session end requests a short best-effort flush. A failed request leaves
the turns queued for the same configured ReMe endpoint. Diagnostics in `hooks.log`
contain status and error types; pending conversation text lives in `queue/`.
