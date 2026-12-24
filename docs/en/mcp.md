# MCP

Use MCP to let an assistant call ReMe tools directly. A service URL is enough to search notes, read summaries or edit files. Add a local bridge to transfer files between the workspace and the client machine.

## Choose a connection

| Goal | Connection | Client setting |
| --- | --- | --- |
| Search, read summaries or edit workspace files | Network MCP, the simplest option | A Streamable HTTP URL |
| Also move files to or from the client machine | Local stdio bridge | Permission to launch `reme` and a dedicated transfer directory |

Both options connect to the [quick start file service](./installation.md#start). Reuse the running service, or restart it with the original workspace and storage settings.

## Option 1 · Connect by URL

Add an MCP server called `reme` in your client. Choose `Streamable HTTP` and enter this URL.

```text
http://127.0.0.1:2333/mcp
```

`127.0.0.1` refers to the machine running the client. A container needs an address it can reach. For authenticated services, configure the [`X-ReMe-API-Token`](./runtime.md#token) header in the client.

Network MCP uses `streamable-http` by default. To check the connection from another terminal, specify `backend=mcp` and the service address.

```bash
reme shell backend=mcp host=127.0.0.1 port=2333 cmd="echo hello"
```

## Verify a tool call

Refresh the tool list and look for `reme_shell`. Ask the assistant to try it.

> Use the ReMe Shell tool to run `echo hello`. Show me its exact output. Tell me if the tool is unavailable.

Expand the tool trace. Look for a call with the arguments below and the result `hello`. The chat reply alone cannot confirm a tool call.

```json
{"cmd":"echo hello"}
```

Now try a real query. If you created the [sample notes](./quick_start.md#notes), ask the assistant to find Tuesday’s record.

| Task | Tool | Arguments |
| --- | --- | --- |
| Search notes | `reme_search` | `{"query":"accepted","path":"remefs://project/mailer"}` |
| Read a file | `reme_shell` | `{"cmd":"cat remefs://project/mailer/tue.md"}` |
| Read a project decision | `reme_list_context` | `{"type":"project","project_name":"mailer"}` |

Some clients prefix tool names. Use the names shown in your session. If you find notes but no summary, check that you [saved the project summary](./quick_start.md#summary). To test the same MCP endpoint independently of your client, query it from the terminal.

```bash
reme list_context backend=mcp host=127.0.0.1 port=2333 \
  type=project project_name=mailer
```

## Option 2 · Transfer local files {#stdio}

Network MCP works inside the ReMe workspace. To transfer local files, create a dedicated folder on the client machine. Note the two absolute paths printed below.

```bash
command -v reme
mkdir -p "$HOME/reme-transfers" && (cd "$HOME/reme-transfers" && pwd -P)
```

Add a stdio server in your client. The snippet shows the command and arguments only. The surrounding format depends on your client. Substitute both paths and limit access to the dedicated folder.

```json
{
  "command": "/opt/reme/bin/reme",
  "args": ["mcp", "host=127.0.0.1", "port=2333", "transfer_dir=/home/me/reme-transfers"]
}
```

The client launches the [bridge](../../reme/services/mcp/bridge.py). It forwards ordinary calls and adds `reme_upload` and `reme_download` when the service permits them. Pass `REME_API_TOKEN` to the process if required.

For example, call `reme_download` with these arguments to download Tuesday’s note. Substitute your actual folder and choose a new filename.

```json
{"remefs_path":"remefs://project/mailer/tue.md","local_path":"/home/me/reme-transfers/tue.md"}
```

## Troubleshooting

- **Connection failed.** Run `reme health_check` and check [server settings](../../reme/services/http/server.py) for `mcp_enabled` and `mcp_path`. The default URL ends in `/mcp`.
- **HTTP works but a tool is missing.** Check [job visibility](./runtime.md). Only non-streaming jobs exposed as tools can appear in the [MCP list](../../reme/services/mcp/tools.py). Local transfers never appear on the network endpoint.
- **Local transfer failed.** Confirm that the folder exists and the absolute path is inside the [allowed directory](../../reme/components/client/transfer.py).

## Why can the terminal find something the assistant missed? {#compare}

Compare reads of one known file. After the [memory exercise](./quick_start.md#notes), run this in your terminal and ask the assistant to pass the quoted command to `reme_shell`.

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

- **Both read the same line.** The file is visible. For missing decisions, [check for a summary](./quick_start.md#summary) and verify the project name sent to the tool.
- **Only the terminal succeeds.** Compare host and port, then [tool and path permissions](./runtime.md). Inside a container, `127.0.0.1` refers to that container.
- **Neither succeeds.** [Check the workspace](./troubleshooting.md#workspace) and confirm the service still uses the exercise directory.
