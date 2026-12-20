# Connect an existing agent

Give a terminal agent the [user Skill](./reference/skills.md) and make `reme` available in its shell. Use MCP for clients that call tools directly.

## One-shot and service calls

```bash
reme start config=file_system job=version
reme health_check
reme shell cmd="cat remefs://project/tue.md"
```

The first command runs a local job and exits. The next two use the running [quick start](./quick_start.md) service. Add `host=… port=…` to select a remote address and pass credentials through `REME_API_TOKEN`.

## Standard input {#stdin}

```bash
reme apply_patch < changes.patch
reme python < script.py
```

Prepare the patch or script on the host. Supply the body once, through either standard input or an argument.

## HTTP and MCP {#http-api}

This local example assumes no token. Use the matching credentials for an authenticated service.

```bash
curl -sS http://127.0.0.1:2333/shell -H 'Content-Type: application/json' \
  -d '{"cmd":"cat remefs://project/tue.md"}'
```

Connect a network MCP client to `http://127.0.0.1:2333/mcp`. Call `reme_shell` with the same JSON arguments. Authorization and transport determine which jobs are available.

## File transfers {#file-transfers}

```bash
mkdir -p "$PWD/transfers"
reme download remefs_path=remefs://project/tue.md local_path="$PWD/transfers/tue.md"
reme upload local_path="$PWD/transfers/tue.md" remefs_path=remefs://resource/copy.md
```

`local_path` is an absolute client path. To expose local transfers to an MCP client, launch `reme mcp transfer_dir=/absolute/path/to/transfers` as a local stdio process. Choose an existing dedicated directory. The network MCP endpoint excludes client file transfers.
