# ReMe for Gemini CLI

[中文说明](./README_ZH.md)

The extension searches ReMe before an agent turn and records completed user and assistant
turns. ReMe stores the durable Markdown memory. The extension also exposes ReMe's MCP tools.

## Install

Installation was verified with Gemini CLI 0.55.1. Use a host with [extension hooks](https://geminicli.com/docs/hooks/)
and Python 3.11+ available as `python3` on PATH. Install `fastmcp>=4.1.4,<5` in that environment for the stdio bridge.

The ReMe service can run in a separate environment or on another machine. Follow the
[Quick Start](https://reme.agentscope.io/en/quick_start) to install `reme-ai[core]` and configure the
server-side model and provider credentials for `auto_memory`. Start the HTTP service:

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
If the server processes a batch but its acknowledgement is lost, a later session may submit it again.

## Verify recording and recall

Call ReMe's `health_check` and `version` in Gemini CLI. Set `memory_interval` to `1` and complete a turn
containing a distinctive fictional fact in a test workspace. Check `hooks.log` for `memory_saved` and
`queue/` for the corresponding `.done` receipt. In a fresh session, ask for the fact and check the
Markdown source path in the recall result.
