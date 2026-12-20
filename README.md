<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center" class="reme-badges">
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python Version"></a>
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/pypi/v/reme-ai.svg?logo=pypi" alt="PyPI Version"></a>
  <a href="https://pepy.tech/project/reme-ai/"><img src="https://img.shields.io/pypi/dm/reme-ai" alt="PyPI Downloads"></a>
  <a href="https://github.com/agentscope-ai/ReMe"><img src="https://img.shields.io/github/commit-activity/m/agentscope-ai/ReMe?style=flat-square" alt="GitHub commit activity"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-black" alt="License"></a>
  <a href="https://reme.agentscope.io/en/"><img src="https://img.shields.io/badge/docs-ReMe-blue" alt="Documentation"></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/English-Click-yellow" alt="English"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/简体中文-点击查看-orange" alt="简体中文"></a>
  <a href="https://github.com/agentscope-ai/ReMe"><img src="https://img.shields.io/github/stars/agentscope-ai/ReMe?style=social" alt="GitHub Stars"></a>
  <a href="https://deepwiki.com/agentscope-ai/ReMe"><img src="https://img.shields.io/badge/DeepWiki-Ask_Devin-navy.svg" alt="DeepWiki"></a>
</p>

<p align="center" class="reme-badges">
  <a href="https://trendshift.io/repositories/20528"><img src="https://trendshift.io/api/badge/repositories/20528" alt="ReMe · GitHub Trending (Trendshift)" width="250" height="55"></a>
</p>

<p align="center">
  <strong>A local-first memory file system and a unified context layer for AI agents.</strong>
</p>

## What is ReMe?

ReMe is an open-source, local-first memory system for AI agents. It combines a **Memory File System** with a **Unified Context Layer**.

The Memory File System lets agents read, write and organize memory as Markdown files using familiar shell commands and Python. The optional Unified Context Layer turns authorized conversations into shared memory so agents can pick up work across sessions, share context across tools and flag important changes for your personal assistant.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agents can work directly with files through the CLI or MCP. The optional Context Layer turns session logs into shared memory in the same ReMe file system.">

## Why ReMe?

- **A unified, centralized context layer.** Agents share handoffs, project decisions and long-term preferences across sessions. When a change calls for your decision, ReMe can send a reminder with supporting evidence to your personal assistant’s inbox. → [Shared context](https://reme.agentscope.io/en/context) · [Proactive reminders](https://reme.agentscope.io/en/reminder)
- **A file system agents already know how to use.** Agents can find evidence with Linux-style shell commands and pipelines. With Python CodeAct, they can write custom logic to search across files, remove duplicates and save a handoff in one sandboxed call. → [Shell](https://reme.agentscope.io/en/shell) · [Python CodeAct](https://reme.agentscope.io/en/python)
- **Memory as File, File as Memory.** Markdown holds the memory, and YAML frontmatter stores summaries and tags. ReMe can rebuild its BM25 index, tag index and link graph from these files. Search results point to specific lines in notes, and handoffs trace back to captured conversations. → [Memory search](https://reme.agentscope.io/en/memory_search) · [Session capture](https://reme.agentscope.io/en/connector)

## 📰 Latest Updates

- [2026.12] - **`NEW`** **[Introducing ReMe5](https://reme.agentscope.io/en/blog/reme5)** — a local-first memory file system and a unified context layer for AI agents.

## Quick start

An email arrived twice. Should you increase the retry count? Use the `file_system` preset to investigate without a model, API key or session collection.

**1. Start ReMe.** Open two terminals at the [repository root](https://github.com/agentscope-ai/ReMe) with the same Python 3.11+ virtual environment and a Rust toolchain. Run these commands in the first terminal and leave the service running.

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

**2. Find out what happened to mail 42.** In the second terminal, save two notes and search them. Use an empty demo workspace because `Add File` overwrites files with the same names.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: project/mon.md
+The client timed out sending mail 42.
+TODO trace mail 42
*** Add File: project/tue.md
+The server accepted mail 42 before the timeout.
+TODO trace mail 42
+TODO test retries with the same message ID
*** End Patch
PATCH

reme shell cmd="rg -n 'mail 42' remefs://project"
```

The first line of `tue.md` explains the risk. **The server accepted the email before the client timed out.** Retrying could send it twice.

**3. Leave a handoff.** The notes contain three TODO lines but only two tasks. This script merges duplicates and keeps every source path and line number.

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text, []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
PY

reme shell cmd="cat remefs://project/handoff.md"
```

```text
TODO trace mail 42 (remefs://project/mon.md#2, remefs://project/tue.md#2)
TODO test retries with the same message ID (remefs://project/tue.md#3)
```

Open `.reme-shell-demo/mailer/project/handoff.md` in your editor to see the same list. The script uses `create_only=True` to protect an existing handoff. Use a fresh workspace to repeat the demo.

<details>
<summary>Change storage backends and keep the same remefs:// paths</summary>

ReMe stores files locally by default. SSH, SFTP and SQLite are also built in. Other databases require a custom storage adapter. Switching backends does not migrate existing files. To try SQLite, stop the current service, start an empty workspace and repeat steps 2 and 3 of the quick start.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[Files and permissions](https://reme.agentscope.io/en/file_system) · [Docker and backups](https://reme.agentscope.io/en/deployment) · [Custom storage](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

## Context layer

With the `default` preset, [Harness Watchers](https://reme.agentscope.io/en/connector) capture new Codex and Claude Code messages under `resource/`. Plugins can add other harnesses. When a turn ends, each configured inbox receives a reference to the saved lines. [Context Agents](https://reme.agentscope.io/en/context_agent) follow those references to maintain shared Markdown memory at [three levels](https://reme.agentscope.io/en/memory).

| Scope | What the next agent can learn | Example file |
| --- | --- | --- |
| Session | What happened to mail 42 and which test to run next | `auto_memory/codex/<id>/OVERVIEW.md` |
| Project | Why the team wants to verify deduplication before changing the retry policy | `project/mailer/OVERVIEW.md` |
| Global | Which preferences apply across projects, such as the user's preferred language | `global/OVERVIEW.md` |

### Share context across sessions

**Choose which logs to share with the model.** By default, `reme start` watches `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the configured model. Follow the [configuration guide](https://reme.agentscope.io/en/configuration) to set your model, `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS`. For project memory, [map your working directories](https://reme.agentscope.io/en/context) to a project.

Stop the first service and start a separate workspace for this example.

```bash
python -m pip install ./rust -e ".[core]"
reme start config=default workspace_dir=.reme-shell-demo/context
```

ReMe starts at the end of each log by default. Start a new conversation in a directory you authorized. Once ReMe has processed it, use the second terminal to see which records are available.

```bash
reme list_context type=session
reme list_context type=project
reme list_context type=global
```

A personal agent can also use `reme manage_reminder action=list status=pending` to check [pending reminders](https://reme.agentscope.io/en/reminder).

## Use ReMe with your agent

- **CLI.** Give an agent that can run `reme` the [ReMe Skill](reme/builtin/skills/reme/SKILL.md). It can call `reme shell`, `reme python` and `reme search` directly.
- **MCP.** Connect your client to `http://127.0.0.1:2333/mcp` while the service is running.

Try one of these prompts in a new session, depending on which workspace is running.

> **Quick start** — Read `remefs://project/handoff.md` with ReMe and check the original notes from both days. Should we increase the email retry count? Cite the evidence and suggest the next test.

> **Context layer** — Find my latest Codex handoff in ReMe. What did we verify, what remains open and where should I start?

[Integration guide](https://reme.agentscope.io/en/integration) · [Command reference](https://reme.agentscope.io/en/reference/jobs) · [Built-in skills](https://reme.agentscope.io/en/reference/skills)

## Extend ReMe

| What you want to contribute | Where to start |
| --- | --- |
| Support another agent’s session logs | Build a [Harness Connector](https://reme.agentscope.io/en/plugins/harness_connector) to feed a new log format to the existing inboxes and Context Agents. |
| Turn domain events into notes or reminders | Build a [domain Context Agent](https://reme.agentscope.io/en/plugins/domain_context_agent). [Finance Watch](https://reme.agentscope.io/en/plugins/finance-watch) shows how to process financial news and market changes. |

## Research and benchmarks

| Paper | Research question |
| --- | --- |
| [ReMe · Findings of ACL](https://aclanthology.org/2026.findings-acl.829/) | How can an agent turn past experience into procedures it can reuse and refine? |
| [ExpG](https://arxiv.org/abs/2608.03403) | Which lessons from earlier tool calls help an agent choose its next action? [Experiments](https://reme.agentscope.io/en/benchmarks/toolmemory) |
| [HoMe](https://arxiv.org/abs/2611.34624) | How can evaluation failures guide improvements to a memory system? [Method and results](https://github.com/agentscope-ai/ReMe/blob/afac2d7814d18a037ddffecd1383646a27f94026/docs/en/blog_20261124.md) |

These archived reports describe earlier versions of ReMe. They document the original models, datasets and evaluation settings.

[LongMemEval](https://reme.agentscope.io/en/benchmarks/longmemeval), [BEAM](https://reme.agentscope.io/en/benchmarks/beam), [MemLens](https://reme.agentscope.io/en/benchmarks/memlens), [MobileMem](https://reme.agentscope.io/en/benchmarks/mobilemem), and [π-Bench](https://reme.agentscope.io/en/benchmarks/pibench).

<details>
<summary>Cite the software</summary>

```bibtex
@software{ReMe2026,
  title = {Remember me, Refine me: Memory Management Kit for Agents},
  author = {{ReMe Team}},
  url = {https://reme.agentscope.io},
  year = {2026}
}
```

</details>

---

[Previous version · ReMe 4 (v0.4.2.3)](https://github.com/agentscope-ai/ReMe/tree/v0.4.2.3) · [Contributing](https://reme.agentscope.io/en/contributing) · [Issues](https://github.com/agentscope-ai/ReMe/issues) · <a href="./LICENSE">Apache 2.0</a>
