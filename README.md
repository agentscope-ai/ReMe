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

ReMe is an open-source memory system for AI agents. The **ReMe File System** stores memories as local Markdown files by default. You can edit them directly, and agents can search, read and update the same files with shell commands or Python.

ReMe’s optional **unified context layer** turns conversations you authorize into shared memory. Start a task in Codex and pick it up in Claude Code with the decisions and next steps from your previous session. ReMe can also send reminders to your personal assistant’s inbox.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe captures session logs, indexes shared context and sends reminders. Agents work with memory files through shell commands and Python.">

## Why ReMe?

- **A unified, centralized context layer.** Agents share handoffs, project decisions and long-term preferences across sessions. When a change calls for your decision, ReMe can send a reminder with supporting evidence to your personal assistant’s inbox. → [Shared context](https://reme.agentscope.io/en/context) · [Proactive reminders](https://reme.agentscope.io/en/reminder)
- **A file system agents already know how to use.** Agents can find evidence with Linux-style shell commands and pipelines. With Python CodeAct, they can write custom logic to search across files, remove duplicates and save a handoff in one sandboxed call. → [Shell](https://reme.agentscope.io/en/shell) · [Python CodeAct](https://reme.agentscope.io/en/python)
- **Memory as File, File as Memory.** Markdown holds the memory, and YAML frontmatter stores summaries and tags. ReMe can rebuild its BM25 index, tag index and link graph from these files. Search results point to specific lines in notes, and handoffs trace back to captured conversations. → [Memory search](https://reme.agentscope.io/en/memory_search) · [Session capture](https://reme.agentscope.io/en/connector)

## 📰 Latest Updates

- [2026.12] - **`NEW`** **[ReMe5 Released](https://reme.agentscope.io/en/blog/reme5)** — a local-first memory file system and a unified context layer for AI agents.

## 🚀 Quick Start

### Installation

Requires Python 3.11+.

**Install from pip**

```bash
pip install "reme-ai[core]"
```

**Install from source** (requires [Rust](https://rustup.rs/) 1.100.1)

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install ./rust -e ".[core]"
```

### Start ReMe Service

By default, ReMe watches Codex and Claude Code sessions and sends selected content to your model. [Configure your model and log sources](https://reme.agentscope.io/en/configuration), then leave ReMe running in the first terminal.

```bash
reme start

# Custom host, port and workspace
# reme start service.host=127.0.0.1 service.port=2444 workspace_dir=./.reme-demo
```

### 5-Minute ReMe Demo

Open a second terminal in the same Python environment. The ReMe CLI defaults to `127.0.0.1:2333`. For the custom service above, add `host=127.0.0.1 port=2444` to each command.

**`reme shell` — Write two notes and find their tasks**

Use a fresh workspace. The example overwrites `mon.md` and `tue.md` in `project/`.

```bash
reme shell <<'SH'
echo 'TODO trace mail 42' > remefs://project/mon.md
echo 'TODO trace mail 42' > remefs://project/tue.md
echo 'TODO test retries' >> remefs://project/tue.md
rg -n '^TODO ' remefs://project | head -n 5
SH
```

**Output**

```text
remefs://project/mon.md:1:TODO trace mail 42
remefs://project/tue.md:1:TODO trace mail 42
remefs://project/tue.md:2:TODO test retries
```

**`reme python` — Save and print the two unique tasks**

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project", glob="*.md")
tasks = sorted({hit.text.strip() for hit in notes})
handoff = "\n".join(tasks)
reme.tee("remefs://project/handoff.md", stdin=handoff, create_only=True)
print(handoff)
PY
```

**Output**

```text
TODO test retries
TODO trace mail 42
```

**`reme list_context` — Check the latest session**

```bash
reme list_context type=session limit=1
```

**Sample output** (`session.items[0]`)

```json
{
  "description": "Trace mail 42 and test retries with the same message ID.",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42"
}
```

This example assumes ReMe has [processed a Codex session](#context-layer). In a fresh workspace, the two notes alone leave `items` empty.

[Full example with `reme apply_patch` and source references](https://reme.agentscope.io/en/quick_start)

<details>
<summary>Change storage backends and keep the same remefs:// paths</summary>

ReMe stores files locally by default. SSH, SFTP and SQLite are also built in. Other databases require a custom storage adapter. Switching backends does not migrate existing files. To try SQLite, stop the current service, start an empty workspace and repeat the shell and Python examples.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[Files and permissions](https://reme.agentscope.io/en/file_system) · [Docker and backups](https://reme.agentscope.io/en/deployment) · [Custom storage](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

## 🤝 Use ReMe with Your Agent

Keep ReMe running and save the [ReMe Skill](reme/builtin/skills/reme/SKILL.md) as `reme/SKILL.md` in your agent’s skills directory. Run `reme health_check` in the agent’s terminal. If it returns `healthy`, the agent can use the ReMe CLI.

After the demo, try this in a new session.

> Use ReMe to read `remefs://project/handoff.md`. Which task appears in both `mon.md` and `tue.md`? Cite the file paths and line numbers.

[Integration guide](https://reme.agentscope.io/en/integration) · [Command reference](https://reme.agentscope.io/en/reference/jobs)

## Context layer

With the `default` preset, [Harness Watchers](https://reme.agentscope.io/en/connector) capture new Codex and Claude Code messages under `resource/`. Plugins can add other harnesses. When a turn ends, each configured inbox receives a reference to the saved lines. [Context Agents](https://reme.agentscope.io/en/context_agent) follow those references to maintain shared Markdown memory at [three levels](https://reme.agentscope.io/en/memory).

| Scope | What the next agent can learn | Example file |
| --- | --- | --- |
| Session | What happened to mail 42 and which test to run next | `auto_memory/codex/<id>/OVERVIEW.md` |
| Project | Why the team wants to verify deduplication before changing the retry policy | `project/mailer/OVERVIEW.md` |
| Global | Which preferences apply across projects, such as the user's preferred language | `global/OVERVIEW.md` |

### Share context across sessions

**Choose which logs to share with the model.** By default, `reme start` watches `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the configured model. Follow the [configuration guide](https://reme.agentscope.io/en/configuration) to set your model, `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS`. For project memory, [map your working directories](https://reme.agentscope.io/en/context) to a project.

Restart ReMe if you changed the configuration. ReMe starts at the end of each log by default. Start a new conversation in a directory you authorized. Once ReMe has processed it, rerun the `reme list_context` command above.

A personal agent can also use `reme manage_reminder action=list status=pending` to check [pending reminders](https://reme.agentscope.io/en/reminder).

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
