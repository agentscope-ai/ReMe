# Connect an existing agent

Give a terminal agent the [user Skill](./reference/skills.md) and make `reme` available in its shell. Use MCP for clients that call tools directly.

Save the [ReMe Skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme/SKILL.md) as `reme/SKILL.md` under the client's skills directory. Run `reme health_check` in the agent’s terminal. After the [quick start](./quick_start.md), try this in a new session.

> Check both notes in `remefs://project/mailer/`. Which task appears twice? Cite the file paths and line numbers.

Expect the agent to find `trace message 42` in both `mon.md` and `tue.md`. If it cannot find the file, check that both terminals use the same service address and workspace.

## One-shot and service calls

```bash
reme start config=file_system job=version
reme health_check
reme shell cmd="cat remefs://project/mailer/tue.md"
```

The first command runs a local job and exits. The next two use the running [quick start](./quick_start.md) service. Add `host=… port=…` to select a remote address and pass credentials through `REME_API_TOKEN`.

## Standard input {#stdin}

```bash
reme apply_patch < changes.patch
reme python < script.py
```

Prepare the patch or script on the host. Supply the body once, through either standard input or an argument.

## HTTP and MCP {#http-api}

![Three interfaces to one context query](../figure/reme5/hub.svg)

This local example assumes no token. Use the matching credentials for an authenticated service.

```bash
curl -sS http://127.0.0.1:2333/shell -H 'Content-Type: application/json' \
  -d '{"cmd":"cat remefs://project/mailer/tue.md"}'
```

Connect a network MCP client to `http://127.0.0.1:2333/mcp`. Call `reme_shell` with the same JSON arguments. Authorization and transport determine which jobs are available.

## File transfers {#file-transfers}

```bash
mkdir -p "$PWD/transfers"
reme download remefs_path=remefs://project/mailer/tue.md local_path="$PWD/transfers/tue.md"
reme upload local_path="$PWD/transfers/tue.md" remefs_path=remefs://project/mailer/copy.md
```

`local_path` is an absolute client path. To expose local transfers to an MCP client, launch `reme mcp transfer_dir=/absolute/path/to/transfers` as a local stdio process. Choose an existing dedicated directory. The network MCP endpoint excludes client file transfers.
