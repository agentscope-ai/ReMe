---
title: Agent Integrations
description: Connect ReMe to agents through the CLI, HTTP, MCP, Skills, and host adapters.
---

# Agent Integrations

ReMe keeps memory in an independent service and a user-owned workspace. Multiple agents can call the same memory system without binding storage to one model or host.

## Choose an interface

| Scenario | Recommended interface |
|---|---|
| Local script or hook | ReMe CLI |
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
| Other coding agents | `reme_memory` Skill or MCP |

## General memory loop

1. Before answering, call `search` for relevant memory.
2. Use `read` on high-value results and `traverse` when relationships matter.
3. Retain workspace-relative source paths in the answer.
4. At session end, pass source messages to `auto_memory`.
5. Let background or scheduled workflows consolidate daily notes into digest memory.

An empty search result must remain empty; do not present model inference as recalled history.

## MCP

The default HTTP service exposes streamable HTTP MCP at `http://127.0.0.1:2333/mcp`. Common tools include `search`,
`read`, `traverse`, `list`, `auto_memory`, and `proactive_read`.

Use `service.jobs` to expose a read-only subset or keep write tools in a separate configuration.

## CLI and Skill

`skills/reme_memory/SKILL.md` defines a general workflow for agents that can run local commands: installation checks, service discovery, retrieval, reading, and persistence boundaries.

It deliberately avoids silently modifying Python environments, stopping unknown processes on port conflicts, writing recalled tool output back as conversation source, or persisting credentials.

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

## Community companions

- [SemanticMemory](https://github.com/star-nebula/SemanticMemory) keeps reviewed current facts, source quotes, decisions, and tasks as Markdown, with an optional `reme_ref` pointer back to ReMe evidence. It is an independent community project, not part of ReMe core. See the [community introduction](https://github.com/agentscope-ai/ReMe/discussions/703).

## Production guidance

- choose a stable absolute `workspace_dir`;
- reuse a service discovered by `reme find_reme`;
- treat `reme help` as the active Job contract;
- apply timeouts and failure logging to writes;
- do not block the host's core response path when memory is temporarily unavailable;
- use authentication, TLS, and a minimal Job allowlist for remote access.
