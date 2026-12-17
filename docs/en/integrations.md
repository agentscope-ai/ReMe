---
title: Agent Integrations
description: Connect ReMe to agents through the CLI, HTTP, MCP, Skills, and host adapters.
---

# Agent Integrations

ReMe keeps memory in an independent service and a user-owned workspace. Multiple agents can call the same memory system without binding storage to one model or host.

## Choose an interface

| Scenario | Recommended interface |
|---|---|
| Agents with terminal access, scripts and hooks | [ReMe CLI](./reference/cli.md) |
| Application backend | HTTP Client |
| Tool-protocol host | MCP |
| DeepSeek Harness | [`@agentscope-ai/reme-dsh-plugin`](./integrations/dsh.md) profile bundle |
| OpenClaw | [`@agentscope-ai/reme-openclaw-plugin`](./integrations/openclaw.md) |
| Claude Code | [Start ReMe, then install the plugin](./integrations/claude-code.md) |
| Qoder | [Start ReMe, then install the plugin](./integrations/qoder.md) |
| ZCode | [Start ReMe, then install the plugin](./integrations/zcode.md) |
| Gemini CLI | [Start ReMe, then install the extension](./integrations/gemini-cli.md) |
| Hermes Agent | Memory provider adapter |
| Codex | [Start ReMe, then install the plugin](./integrations/codex.md) |

## Start with the CLI

Run `reme start config=file_system` in an environment with ReMe installed, or connect to a running service. Give the agent the [ReMe skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme/SKILL.md) and let it run these commands in an authorized terminal.

```bash
reme health_check
reme help
reme search query="release" limit=5
reme shell cmd="rg -n 'TODO' remefs://daily"
```

Use `cat` or `sed` in `reme shell` to verify the source. Cite the file path and line numbers. Change text with `reme apply_patch` and process multiple files with `reme python`. The [quick start](./quick_start.md) walks through an example.

The CLI connects over HTTP by default. Add `host=… port=…` for a remote service. For lookup only, restrict the service with `service.jobs: [search, list_tags, traverse]`. The default shell can write files.

## MCP

For clients that only support tool calls, connect to `http://127.0.0.1:2333/mcp`. For example, `reme shell cmd="cat remefs://daily/plan.md"` maps to `reme_shell` with `{"cmd":"cat remefs://daily/plan.md"}`. See the [CLI and tool mapping](./reference/cli.md#cli-aliases).

## DeepSeek Harness

Install the self-contained [DeepSeek Harness plugin](./integrations/dsh.md):

```bash
dsh plugin --profile web add @agentscope-ai/reme-dsh-plugin
```

Release links: [Awesome DSH Plugin](https://awesome-dsh-plugin.com/p/agentscope-ai/ReMe--integrations-dsh/) and
[npm](https://www.npmjs.com/package/@agentscope-ai/reme-dsh-plugin).

It injects long-term-memory usage guidance into new root-agent sessions and exposes the read-only `reme_search` tool;
it does not preload the full memory history into the prompt. Completed user/assistant turns can be submitted to
`auto_memory` in background batches, while a timezone-aware schedule runs `auto_dream` to consolidate daily notes.

DSH settings configure the endpoint, guidance language, search limits, capture interval, root-agent filtering, and
consolidation schedule. The ReMe Status page exposes Overview, Auto Memory, Memory Consolidation, Components, Journal,
and Personal Knowledge Base views. Runtime counters are diagnostic state; workspace Markdown remains the durable source
of truth.

## OpenClaw

Install the independently published [OpenClaw plugin](./integrations/openclaw.md):

```bash
openclaw plugins install clawhub:@agentscope-ai/reme-openclaw-plugin
```

Release links: [ClawHub](https://clawhub.ai/agentscope-ai/plugins/reme-openclaw-plugin) and
[npm](https://www.npmjs.com/package/@agentscope-ai/reme-openclaw-plugin). The plugin provides its own host-specific
ReMe HTTP boundary and release lifecycle.

## Claude Code

Start the ReMe HTTP service, then install the [ReMe plugin in Claude Code](./integrations/claude-code.md).
The installed plugin supplies automatic recall, completed-turn recording, and memory queries through its
bundled hooks, MCP tools, and skill. This host uses the plugin installation flow.

## Codex

Start the ReMe HTTP service, install the [ReMe plugin in Codex](./integrations/codex.md), and trust its
hooks in `/hooks`. Open a new conversation to use automatic recall, recording, and the plugin's memory tools.
This host also uses the plugin installation flow. Each host keeps its own plugin configuration and retry
queue; the ReMe service owns memory storage and consolidation.

## Qoder

Start the ReMe HTTP service, then install the [ReMe plugin in Qoder](./integrations/qoder.md). The
plugin bundles lifecycle hooks, an MCP bridge, and the `reme-memory` skill. Qoder loads all bundled
components as one user-scoped plugin; no manual `settings.json` hooks are required.

Qoder transcripts use the same user/assistant JSONL shape as Claude Code. The bundled adapter
captures completed turns, queues failed writes for retry, and submits them through the configured
HTTP Job API. Keep the ReMe service running while using the plugin.

## ZCode

Start the ReMe HTTP service, then add the local marketplace for the
[ReMe plugin in ZCode](./integrations/zcode.md). The plugin bundles lifecycle hooks, an MCP bridge,
and the `reme-memory` skill as one installable package.

ZCode exposes only seven Hook events, and its `async` Hook field currently runs in the foreground.
The adapter caches each user prompt at `UserPromptSubmit`, pairs it with the final response at
`Stop`, and starts a detached delivery process. `SessionStart` retries residual batches. Failed
writes remain in the endpoint-scoped local queue.

## Hermes Agent

`integrations/hermes_agent/` provides a memory provider that connects to an independent ReMe HTTP service. It recalls context before model calls and asynchronously invokes `auto_memory` after each turn. Its `config_schema.py` is rendered by Hermes' generic memory settings UI.

## Production guidance

- choose a stable absolute `workspace_dir`;
- reuse a service discovered by `reme find_reme`;
- treat `reme help` as the active Job contract;
- apply timeouts and failure logging to writes;
- do not block the host's core response path when memory is temporarily unavailable;
- use authentication, TLS, and a minimal Job allowlist for remote access.
