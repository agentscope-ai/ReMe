<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center" class="reme-badges">
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python Version"></a>
  <a href="https://pypi.org/project/reme-ai/"><img src="https://img.shields.io/badge/PyPI-reme--ai-blue?logo=pypi" alt="reme-ai on PyPI"></a>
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
  <strong>Memory Management Kit for Agents - Remember Me, Refine Me.</strong>
</p>

## 💡 What is ReMe?

Today’s AI models are rarely short on intelligence—what’s missing in every conversation is **your complete, up-to-date context**. Good context management means never having to re-explain your preferences, project progress, or work history every time you switch tools or start a new session.

**ReMe** extends chat memory into a **Personal Context Layer**. It provides a foundation for personal AI assistants and lets team and enterprise agents build up and reuse context over time.

- **What it manages ([Unified Context Layer](https://reme.agentscope.io/en/principles/context_agent))** — ReMe brings together sessions from **multiple agent harnesses** (e.g., Codex, Claude Code, and OpenClaw). Extensible connectors capture **context beyond chat**, including meeting notes, screen content, news, calendars, and GitHub activity. ReMe supports **multiple modalities** (text, images, and video transcripts).
- **How it operates ([Memory Infrastructure · ReMeFS](https://reme.agentscope.io/en/principles/memory_fs))** — ReMe stores memories as Markdown files (*Memory as File*). Agents use **[Shell](https://reme.agentscope.io/en/guide/shell)** commands and **[Python](https://reme.agentscope.io/en/guide/python)** code to inspect, analyze, and update those files directly at `remefs://` paths.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe architecture: pluggable storage beneath remefs://, Shell and Python with rebuildable indexes, multi-source Connectors, active Context Agents, and shared access across AI agents.">

## ✨ Why ReMe?

| Feature | Traditional frameworks | ReMe |
| :--- | :--- | :--- |
| **Interface** | Fixed CRUD APIs | **Shell and Python** over `remefs://` |
| **Source of truth** | Vector or graph DBs | **Markdown files** with rebuildable indexes |
| **Context** | Single-agent chats | **Cross-agent sessions** and external feeds |
| **Updates** | Recall on demand | **Proactive updates** with citations and reminders |
| **Storage** | Tied to one backend | **Local-first** (files, SQLite, SSH/SFTP, custom) |

- **Memory as File, File as Memory.** Edit or move your agents’ [Markdown notes](https://reme.agentscope.io/en/guide/memory_files) directly. Drop your own notes into the workspace so agents can retrieve them by [text, tag, or link](https://reme.agentscope.io/en/guide/memory_search)—all indexes remain rebuildable.
- **Operate on context like a codebase.** Use [Shell](https://reme.agentscope.io/en/guide/shell) to pinpoint source lines and [Python CodeAct](https://reme.agentscope.io/en/guide/python) to deduplicate or aggregate across notes. The same `remefs://` paths work seamlessly [across storage backends](https://reme.agentscope.io/en/developers/plugins/storage_backend).
- **Shared across apps and sessions.** When you switch tools or start a new session, your agent can [review your preferences and project progress](https://reme.agentscope.io/en/guide/context) and pick up where you left off.
- **Context Agents for your domain.** [Connect the events you care about through plugins](https://reme.agentscope.io/en/developers/plugins/domain_context_agent)—from calendars and news to GitHub updates. See [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) for a reference financial workflow that tracks market feeds, updates notes, and [sends timely alerts](https://reme.agentscope.io/en/guide/reminder).

## 📰 Latest Updates

- **December 2026 · ReMe 5 released** — [From Memory Infrastructure to a Context Layer](https://reme.agentscope.io/en/blog/reme5).

## 🚀 Quick Start

Use Python 3.11+ on Linux or macOS. Open two terminals in the same Python environment.

### 1. Install ReMe

Choose one method in **terminal 1**. You can switch modes without reinstalling.

**From PyPI**

```bash
pip install "reme-ai[core]"
```

**From source**

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install -e ".[core]"
```

### 2. Start ReMe

In **terminal 1**, choose one mode and leave the service running.

**File System** lets you read, write and search notes without a model or API key. Start here for the demo below.

```bash
reme start 'plugins=["file-system"]'
```

**Context Agent (default)** loads `default.yaml` and includes the file service. By default, ReMe sends new Codex and Claude Code conversations to your model for summarization. [Configure the model](https://reme.agentscope.io/en/start/quick_start_context#model) first. You can also [limit collection to one client](https://reme.agentscope.io/en/start/quick_start_context#start).

```bash
reme start
```

### 3. Verify the service

In **terminal 2**, run the following command from the directory where you started ReMe.

```bash
reme health_check
```

Once you see `"ready": true`, continue with the demo. ReMe stores your notes in `.reme` under the launch directory by default. See the [installation guide](https://reme.agentscope.io/en/start/installation) for more options.

### 5-Minute ReMe Demo

**A customer received the same email twice.** You and your agent spend two days investigating. When a new agent takes over on Wednesday, how will it know what's left to do?

In terminal 2, run each block in full, including the closing `SH` or `PY`.

**1. Monday and Tuesday · Keep a daily task list**

On Monday, you make a note to check the logs for mail 42. On Tuesday, you carry that task forward and add a test for retries after a timeout.

```bash
reme shell <<'SH'
dir=remefs://session/demo/mail-42
mkdir -p "$dir"
set -C

check='Check the logs for mail 42'
retry='Test retries after a timeout'
test -f "$dir/mon.md" || echo "$check" > "$dir/mon.md"
test -f "$dir/tue.md" || printf '%s\n' "$check" "$retry" > "$dir/tue.md"
SH
```

**2. Tuesday evening · Leave a handoff**

In [`reme python`](https://reme.agentscope.io/en/guide/python), `reme.sort("-u", ...)` returns the same two lines as Shell’s `sort -u`. Pass them directly to `reme.tee` to save the handoff.

```bash
reme python <<'PY'
root = "remefs://session/demo/mail-42"
summary = f"{root}/SUMMARY.md"
if "SUMMARY.md" not in reme.ls(root).splitlines():
    tasks = reme.sort("-u", f"{root}/mon.md", f"{root}/tue.md")
    reme.tee(summary, stdin=tasks)
PY
```

The first two steps run silently. Rerunning them skips existing notes and summaries.

**3. Wednesday · Pick up where you left off**

A new agent connected to the same ReMe service can read yesterday's list with [`reme list_context`](https://reme.agentscope.io/en/guide/reference/jobs#list-context).

```bash
reme list_context
```

In a fresh workspace, look for this session in `session.items`. If the list is empty, wait a few seconds and try again.

```json
[
  {
    "harness": "demo",
    "session_id": "mail-42",
    "path": "remefs://session/demo/mail-42",
    "summary": "Check the logs for mail 42\nTest retries after a timeout"
  }
]
```

The next agent knows which email to trace and what to test. [Use Shell and Python to find out why the email arrived twice](https://reme.agentscope.io/en/start/quick_start).

To summarize new conversations, stop the file service and [set up a model and choose which logs to share](https://reme.agentscope.io/en/start/quick_start_context).

## 🔌 Connect Your Agent to ReMe

Keep ReMe running and follow the [setup guide](https://reme.agentscope.io/en/start/quick_start_agent#skill) to install the [`reme-cli` skill](reme/builtin/skills/reme-cli/SKILL.md) so your agent can run `reme` commands in Bash.

| Harness | Skill location | Official skill setup guide |
| --- | --- | --- |
| Codex CLI | `.agents/skills/reme-cli/SKILL.md` relative to the project root | [Install a project skill](https://developers.openai.com/codex/skills/) |
| Claude Code | `.claude/skills/reme-cli/SKILL.md` relative to the project root | [Choose where skills load](https://code.claude.com/docs/en/skills) |
| QwenPaw | Target agent’s workspace (via `qwenpaw skills install`) | [Install and enable skills](https://qwenpaw.agentscope.io/docs/skills/?lang=en) |

## 🧠 How ReMe Works

**ReMeFS lets agents store and retrieve memories. The unified context layer organizes and shares them across sessions.** Both layers use the same Markdown files, so agents can check the original notes.

### ReMe File System (ReMeFS)

Agents read and write notes using `remefs://` paths. They can [find passages by keyword, tag or link](https://reme.agentscope.io/en/guide/memory_search) and edit them with `reme apply_patch`. ReMe can rebuild every index from the files.

| Task | `reme` subcommands |
| --- | --- |
| Read and process notes in bulk | [`shell`](https://reme.agentscope.io/en/guide/shell) · [`python`](https://reme.agentscope.io/en/guide/python) |
| Find passages, list tags and follow links | [`search`](https://reme.agentscope.io/en/guide/reference/jobs#search) · [`list_tags`](https://reme.agentscope.io/en/guide/reference/jobs#list-tags) · [`traverse`](https://reme.agentscope.io/en/guide/reference/jobs#traverse) |
| Edit text, inspect or update front matter | [`apply_patch`](https://reme.agentscope.io/en/guide/reference/jobs#apply-patch) · [`list_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#list-frontmatter) · [`update_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#update-frontmatter) |
| Preview images and transfer files | [`view_image`](https://reme.agentscope.io/en/guide/reference/jobs#view-image) · [`upload`](https://reme.agentscope.io/en/guide/reference/jobs#upload) · [`download`](https://reme.agentscope.io/en/guide/reference/jobs#download) |

### Unified Context Layer

On Tuesday, you test email retries with Codex. Retrying the same message ID delivers one email before a service restart and two afterward.

1. **Capture the evidence.** A [data connector](https://reme.agentscope.io/en/guide/connector) saves new messages from your authorized Codex session under `remefs://resource/`.
2. **Update the summary.** A [Context Agent](https://reme.agentscope.io/en/principles/context_agent) records “Deduplication fails after a restart” in `SUMMARY.md` and cites both tests in the notes.
3. **Resume in another session.** Claude Code reads the summary with [`reme list_context`](https://reme.agentscope.io/en/guide/context), checks the cited tests and investigates the cause.

ReMe ships two plugins. `file-system` owns storage and indexes. `context` adds collectors and agents with their own inboxes. The [default preset](reme/builtin/config/default.yaml) enables local session capture, three memory agents and [Remy](https://reme.agentscope.io/en/guide/reminder) for reminders. For files alone, run `reme start 'plugins=["file-system"]'`. Check installed plugins with `reme plugin list` and active Jobs with `reme config explain`.

| Data Connector | What it collects | Availability |
| --- | --- | --- |
| [Harness watcher (JSONL)](https://reme.agentscope.io/en/guide/connector#start) | Codex and Claude Code sessions | Enabled in `default` |
| [Harness watcher (SQLite)](https://reme.agentscope.io/en/guide/connector#sqlite) | OpenClaw and Hermes sessions | Off by default. Enable each source separately. |
| [Screen capture](reme/builtin/config/default.yaml) | PNG snapshots of changed screens | Off in all three presets by default |
| [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) | Financial news and release calendars | Optional plugin |

With screen recording permission, add `jobs.capture_screen.enabled=true` to `reme start` to sample the screen every five minutes alongside session capture. ReMe saves changed screens in `remefs://resource/screenshots/`. ReMe keeps screenshots out of Context Agent inboxes and expires them three days after the last observation by default.

| Built-in Context Agent | Scope | Example of what to remember |
| --- | --- | --- |
| `auto_memory` | Session | Reproduced duplicate delivery after a restart. Check the deduplication records next. |
| `auto_project` | [Mapped project](https://reme.agentscope.io/en/guide/project_memory) | The team decided to fix duplicate delivery before increasing the retry limit. |
| `auto_dream` | Global | The user asked for all future test reports to start with the conclusion. |

[Summarize conversations automatically](https://reme.agentscope.io/en/start/quick_start_context) · [Check agent progress](https://reme.agentscope.io/en/guide/manage_agent#status) · [View pending reminders](https://reme.agentscope.io/en/guide/reminder) · [Troubleshoot capture](https://reme.agentscope.io/en/guide/connector#check)

## 🤝 Community and Contributing

Use `from reme import ReMe` for the file system and context layer. To build an application with its own CLI, plugins and credentials, install `reme-app` and import `Application` from `reme_app`. For the FlowLLM API see the [FlowLLM guide](https://flowllm-ai.github.io/flowllm/).

We welcome plugins, core features, performance improvements, tests and documentation.

| Contribution | What you can build |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) | Build a domain-specific assistant such as [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance). |
| [Data Connector](https://reme.agentscope.io/en/developers/plugins/harness_connector) | Import session logs from other agent harnesses or connect [external data sources](https://reme.agentscope.io/en/developers/plugins/domain_context_agent#adapt). |
| [Storage Backend](https://reme.agentscope.io/en/developers/plugins/storage_backend) | Connect ReMeFS to a database, object store or enterprise document system. |
| [Job & Step](https://reme.agentscope.io/en/developers/plugins/job_step) | Add a command such as `mail_status` to the CLI, HTTP API and MCP. |

[Open an issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [Developer guide](https://reme.agentscope.io/en/developers) · [Contributing](CONTRIBUTING.md)

## 📑 Research Papers

| Method | Research area | Paper title | Reference code |
| --- | --- | --- | --- |
| [ReMe](https://reme.agentscope.io/en/research/papers/reme) | Procedural memory | [Remember Me, Refine Me: A Dynamic Procedural Memory Framework for Experience-Driven Agent Evolution](https://aclanthology.org/2026.findings-acl.829/) | [`20b37414`](https://github.com/agentscope-ai/ReMe/tree/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural) |
| [ExpG](https://reme.agentscope.io/en/research/papers/expg) | Tool use | [Towards Robust Tool Use in Agents via Experience-Driven Adaptive Guidance](https://arxiv.org/abs/2608.03403) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory) |
| [HoMe](https://reme.agentscope.io/en/research/papers/home) | Memory system optimization | [HoMe: Toward Practical Harness Optimization of Memory Systems for Personal Assistants](https://arxiv.org/abs/2611.34624) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home) |

## 📊 Benchmark Results

These historical results apply to the listed revisions and [benchmark settings](https://reme.agentscope.io/en/research).

| Benchmark | Result | Code |
| --- | --- | --- |
| [LongMemEval](https://reme.agentscope.io/en/research/benchmarks/longmemeval) | On 250 held-out `cleaned-s` questions, HoMe raised accuracy from 88.8% to **91.6%**. | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval) |
| [BEAM](https://reme.agentscope.io/en/research/benchmarks/beam) | Binary pass rates were **62.0%** at 100K tokens (400 questions) and **60.9%** at 1M (700 questions). | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam) |
| [MemLens](https://reme.agentscope.io/en/research/benchmarks/memlens) | Qwen3.8-Max accuracy was **72.49%** with ReMe Image vs. 65.61% with full history (256K, 189 questions). | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens) |
| [MobileMem-Omni](https://reme.agentscope.io/en/research/benchmarks/mobilemem) | Qwen3.8-Max accuracy was **60.69%** with ReMe Image vs. 46.81% with full history (1,333 visual questions). | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem) |
| [π-Bench](https://reme.agentscope.io/en/research/benchmarks/pibench) | ReMe scored **0.580** on proactivity (PROC) across 5 simulated personas. | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench) |
| [Shell](https://reme.agentscope.io/en/research/performance) | Median `rg` times on Linux (16 × 1 KiB) were **3.78 ms** for Bash, **3.74 ms** for Local and **3.34 ms** for SQLite. | [`402a032a`](https://github.com/agentscope-ai/ReMe/tree/402a032ae85ff3cb10d363b9488e7f17b1ceee13/reme) |

Bash, Local and SQLite matched in all 22 consistency tests. [Reproduce the Shell benchmarks](https://reme.agentscope.io/en/research/performance#reproduce)

## 📚 Documentation

| Section | Key pages |
| --- | --- |
| Quick Start | [Install and run ReMe](https://reme.agentscope.io/en/start/installation) · [Explore memory](https://reme.agentscope.io/en/start/quick_start) · [Connect your agent](https://reme.agentscope.io/en/start/quick_start_agent) · [Explore context](https://reme.agentscope.io/en/start/quick_start_context) |
| How it works | [Architecture](https://reme.agentscope.io/en/principles/architecture) · [Memory file system](https://reme.agentscope.io/en/principles/memory_fs) · [Index architecture](https://reme.agentscope.io/en/principles/indexes/overview) · [Context Agents](https://reme.agentscope.io/en/principles/context_agent) |
| Integrations and APIs | [CLI](https://reme.agentscope.io/en/guide/integration) · [MCP](https://reme.agentscope.io/en/guide/mcp) · [HTTP API](https://reme.agentscope.io/en/guide/http_api) · [Job API](https://reme.agentscope.io/en/guide/reference/jobs) |
| Files and memory | [Workspace and storage](https://reme.agentscope.io/en/guide/file_system) · [Read and edit notes](https://reme.agentscope.io/en/guide/memory_files) · [Search notes](https://reme.agentscope.io/en/guide/memory_search) · [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python) |
| Context management | [Query summaries](https://reme.agentscope.io/en/guide/context) · [Capture sessions](https://reme.agentscope.io/en/guide/connector) · [Bind project directories](https://reme.agentscope.io/en/guide/project_memory) · [Manage background agents](https://reme.agentscope.io/en/guide/manage_agent) · [Reminders](https://reme.agentscope.io/en/guide/reminder) |
| Configuration and deployment | [Configuration files](https://reme.agentscope.io/en/guide/configuration) · [Model configuration](https://reme.agentscope.io/en/guide/model_config) · [Deploy the service](https://reme.agentscope.io/en/guide/deployment) · [Troubleshooting](https://reme.agentscope.io/en/guide/troubleshooting) |
| Developers | [Run your first plugin](https://reme.agentscope.io/en/developers/plugins/) · [Custom Jobs and Steps](https://reme.agentscope.io/en/developers/plugins/job_step) · [Test and package a plugin](https://reme.agentscope.io/en/developers/plugins/testing) |
| Prompts | [Agent templates](https://reme.agentscope.io/en/prompts) · [Built-in skills](https://reme.agentscope.io/en/prompts/skills) · [Tool descriptions](https://reme.agentscope.io/en/prompts#tool/shell) |

## 👥 Contributors

Thank you to everyone who has contributed to ReMe!

<a href="https://github.com/agentscope-ai/ReMe/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=agentscope-ai/ReMe" alt="ReMe contributors" />
</a>

## 📄 Citation

```bibtex
@software{ReMe2026,
  title = {Remember me, Refine me: Memory Management Kit for Agents},
  author = {{ReMe Team}},
  url = {https://reme.agentscope.io},
  year = {2026}
}
```

## ⚖️ License

ReMe is licensed under the <a href="./LICENSE">Apache License 2.0</a>.
