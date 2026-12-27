# MCP

## Connect over HTTP

Start the [file service](./installation.md#start). Choose Streamable HTTP in the MCP client and enter the address below.

```text
http://127.0.0.1:2333/mcp
```

`127.0.0.1` refers to the client machine. A container may need a different address. For a protected service, send `Authorization: Bearer …` with the value of `REME_TOKEN`. Keep the token out of shared config files.

## Verify a tool

Refresh the tools and call `shell` with `{"cmd":"echo hello"}`. After the [memory exercise](./quick_start.md#notes), try reading the note from your assistant.

```json
{"cmd":"cat remefs://project/mailer/tue.md"}
```

The [MCP adapter](../../reme/app/services/mcp.py) publishes exposed Jobs under their names by default. Set `service.mcp.prefix=reme_` to prefix names when connecting several servers. `service.mcp.enabled=false` disables the endpoint. File transfers use the [CLI](./integration.md#file-transfers) or [HTTP](./http_api.md#transfer).

## Local files {#stdio}

A remote tool cannot select a path on your computer. Run `reme upload` or `reme download` locally to transfer files before calling an MCP tool.

## Compare two clients {#compare}

```bash
reme shell cmd="cat remefs://project/mailer/tue.md"
reme help name=list_context
```

Compare the first result with the assistant’s read. Compare the second response with the MCP input schema. For missing results check the service address, loaded plugins and file permissions.
