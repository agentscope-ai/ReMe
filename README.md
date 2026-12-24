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
  <strong>ReMe: Memory Management Kit for Agents - Remember Me, Refine Me.</strong>
</p>

## 💡 What is ReMe?

Today’s AI models are rarely short on intelligence—what’s missing in every conversation is **your complete, up-to-date context**. Good context management means never having to re-explain your preferences, project progress, or work history every time you switch tools or start a new session.

**ReMe 5** moves beyond chat memory to build a **Personal Context Layer**—the foundation for personal AI assistants and a durable context asset for team and enterprise agents. This release upgrades two core dimensions:

- **What it manages ([Unified Context Layer](https://reme.agentscope.io/en/principles/context_agent))** — Expands from chat-extracted snippets to evolving context across **multiple agents** (`Claude Code`, `Codex`, `OpenClaw`, and more), **non-dialogue sources** (meetings, screen context, news, calendars, GitHub via extensible connectors), and **multiple modalities** (text, images, and video transcripts).
- **How it operates ([Memory Infrastructure · ReMeFS](https://reme.agentscope.io/en/principles/memory_fs))** — Builds on ReMe 4’s *Memory as File* philosophy with native, programmable primitives. Riding the coding capabilities of modern models, agents inspect, compute over, and update Markdown memory directly through **[Shell](https://reme.agentscope.io/en/guide/shell)** commands and **[Python](https://reme.agentscope.io/en/guide/python)** code over `remefs://`.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe architecture: pluggable storage beneath remefs://, Shell and Python with rebuildable indexes, multi-source Connectors, active Context Agents, and shared access across AI agents.">

## ✨ Why ReMe?

| Dimension | Conventional Memory Frameworks | ReMe |
| :--- | :--- | :--- |
| **Interface** | Rigid CRUD / `search(top_k)` APIs | **Shell commands & Python code** over `remefs://` |
| **Source of Truth** | Opaque vector or graph databases | **Plain Markdown files**; all indexes are rebuildable |
| **Context Scope** | Single-agent chat history | **Cross-agent sessions + external feeds** (Connectors) |
| **Evolution** | Passive recall on query | **Active compilation**, source-cited updates & reminders |
| **Storage** | Locked to one cloud or DB backend | **Local-first VFS**: Local, SQLite, SSH/SFTP, or custom |

- **Memory as File, File as Memory.** Edit, back up, or move your agents’ [Markdown notes](https://reme.agentscope.io/en/guide/memory_files) directly. Drop your own notes into the workspace so agents can retrieve them by [text, tag, or link](https://reme.agentscope.io/en/guide/memory_search)—all indexes remain rebuildable.
- **Operate on context like a codebase.** Use [Shell](https://reme.agentscope.io/en/guide/shell) to pinpoint source lines and [Python CodeAct](https://reme.agentscope.io/en/guide/python) to deduplicate or aggregate across notes. The same `remefs://` paths work seamlessly [across storage backends](https://reme.agentscope.io/en/developers/plugins/storage_backend).
- **Shared across apps and sessions.** Unify context across **Claude Code, Codex, OpenClaw**, and other agents—no more repeating yourself when switching tools. Preferences and project progress captured in one session [carry over seamlessly](https://reme.agentscope.io/en/guide/context) to the next.
- **Context Agents for your domain.** [Connect the events you care about through plugins](https://reme.agentscope.io/en/developers/plugins/domain_context_agent)—from calendars and news to GitHub updates. See [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) for a reference financial workflow that tracks market feeds, updates notes, and [sends timely alerts](https://reme.agentscope.io/en/guide/reminder).

## 📰 Latest Updates

- **December 2026 · ReMe 5 released** — [From Memory Infrastructure to a Context Layer](https://reme.agentscope.io/en/blog/reme5).

## 🚀 Quick Start

### Installation

Requires Python 3.11+.

```bash
python -m pip install "reme-ai[core]"
```

<details>
<summary>Install from source</summary>

An editable install uses the pinned `reme-engine` package. You can edit Python code without rebuilding Rust.

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

</details>

### Start the ReMe Service

For the demo, start the **file service** in terminal 1 and leave it running. You can read and write notes, run Shell and Python, and query existing summaries without a model.

```bash
reme start config=file_system
```

To also summarize new conversations automatically, [configure a model and grant access to session logs](https://reme.agentscope.io/en/start/quick_start_context), then start the **full service** instead.

```bash
reme start
```

### 5-Minute ReMe Demo

Monday’s task is to trace email 42. On Tuesday, that task is still open and you also need to test retries. In **terminal 2**, combine both days’ tasks into a simulated session summary without duplicates.

**1. Write two notes with [`reme shell`](https://reme.agentscope.io/en/guide/reference/jobs#shell)**

Pipe the first task to `tee` with `|` to write `mon.md`. Redirect the same task to `tue.md` with `>`, then append Tuesday’s extra task with `>>`.

```bash
reme shell <<'SH'
dir=remefs://session/demo/mail-42
if [ ! -d "$dir" ]; then
  mkdir -p "$dir"
  echo 'TODO trace mail 42' | tee "$dir/mon.md" > "$dir/tue.md"
  echo 'TODO test retries' >> "$dir/tue.md"
fi
SH
```

**2. Remove duplicates and save a session summary with [`reme python`](https://reme.agentscope.io/en/guide/reference/jobs#python)**

The `--create-only` flag keeps an existing `SUMMARY.md` intact if you run the demo again.

```bash
reme python <<'PY'
root = "remefs://session/demo/mail-42"
notes = reme.cat(f"{root}/mon.md", f"{root}/tue.md")
tasks = sorted(set(notes.splitlines()))
summary = "\n".join(f"- {task}" for task in tasks)
reme.tee("--create-only", f"{root}/SUMMARY.md", stdin=summary)
PY
```

**3. Read the summary with [`reme list_context`](https://reme.agentscope.io/en/guide/reference/jobs#list-context)**

```bash
reme list_context
```

**Returned session list (`session.items` in a fresh workspace)**

```json
[
  {
    "harness": "demo",
    "session_id": "mail-42",
    "path": "remefs://session/demo/mail-42",
    "summary": "- TODO test retries\n- TODO trace mail 42"
  }
]
```

If the list is empty, wait for the index to refresh and try again.

## 🔌 Connect Your Agent to ReMe

Keep ReMe running and follow the [setup guide](https://reme.agentscope.io/en/start/quick_start_agent#skill) to install the [`reme-cli` skill](reme/builtin/skills/reme-cli/SKILL.md) so your agent can run `reme` commands in Bash.

| Harness | Official skill setup guide |
| --- | --- |
| Codex CLI | [Install a project skill](https://developers.openai.com/codex/skills/) |
| Claude Code | [Choose where skills load](https://code.claude.com/docs/en/skills) |
| QwenPaw | [Install and enable skills](https://qwenpaw.agentscope.io/docs/skills/?lang=en) |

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

| Built-in Context Agent | Scope | Example of what to remember |
| --- | --- | --- |
| `auto_memory` | Session | Reproduced duplicate delivery after a restart. Check the deduplication records next. |
| `auto-project` | [Mapped project](https://reme.agentscope.io/en/guide/project_memory) | The team decided to fix duplicate delivery before increasing the retry limit. |
| `auto-dream` | Global | The user asked for all future test reports to start with the conclusion. |

[Summarize conversations automatically](https://reme.agentscope.io/en/start/quick_start_context) · [Check agent progress](https://reme.agentscope.io/en/guide/manage_agent#status) · [View pending reminders](https://reme.agentscope.io/en/guide/reminder) · [Troubleshoot capture](https://reme.agentscope.io/en/guide/connector#check)

## 🤝 Community and Contributing

We welcome plugins, core features, performance improvements, tests and documentation.

| Contribution | What you can build |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) | Build a domain-specific assistant such as [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance). |
| [Data Connector](https://reme.agentscope.io/en/developers/plugins/harness_connector) | Import session logs from other agent harnesses or connect [external data sources](https://reme.agentscope.io/en/developers/plugins/domain_context_agent#adapt). |
| [Storage Backend](https://reme.agentscope.io/en/developers/plugins/storage_backend) | Connect ReMeFS to a database, object store or enterprise document system. |
| [Job & Step](https://reme.agentscope.io/en/developers/plugins/job_step) | Add a command such as `mail_status` to the CLI, HTTP API and MCP. |

[Open an issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [Developer guide](https://reme.agentscope.io/en/developers) · [Contributing](CONTRIBUTING.md)

## 📊 Benchmarks & Research

The [research overview](https://reme.agentscope.io/en/research) covers five memory and context benchmarks from earlier releases and the ReMe 5 Shell performance tests.

| Area | Resources | Reference code |
| --- | --- | --- |
| Research papers | [Remember Me, Refine Me](https://reme.agentscope.io/en/research/papers/reme) | [`20b37414`](https://github.com/agentscope-ai/ReMe/tree/20b37414cbb0e0dde9a38d08f2aa59edc5af0515) |
| Research papers | [ExpG](https://reme.agentscope.io/en/research/papers/expg) · [HoMe](https://reme.agentscope.io/en/research/papers/home) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606) |
| Long-term memory | [LongMemEval](https://reme.agentscope.io/en/research/benchmarks/longmemeval) · [BEAM](https://reme.agentscope.io/en/research/benchmarks/beam) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) |
| Multimodal memory | [MemLens](https://reme.agentscope.io/en/research/benchmarks/memlens) · [MobileMem-Omni](https://reme.agentscope.io/en/research/benchmarks/mobilemem) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) |
| Proactive assistance | [π-Bench](https://reme.agentscope.io/en/research/benchmarks/pibench) | [`02256ff1`](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/pibench) |
| File system performance | [Shell benchmarks](https://reme.agentscope.io/en/research/performance) · [Reproduce](https://reme.agentscope.io/en/research/performance#reproduce) | [`402a032a`](https://github.com/agentscope-ai/ReMe/tree/402a032ae85ff3cb10d363b9488e7f17b1ceee13/reme) |

## 📚 Documentation

| Section | Key pages |
| --- | --- |
| Quick Start | [Install and run ReMe](https://reme.agentscope.io/en/start/installation) · [Explore memory](https://reme.agentscope.io/en/start/quick_start) · [Connect your agent](https://reme.agentscope.io/en/start/quick_start_agent) · [Explore context](https://reme.agentscope.io/en/start/quick_start_context) |
| How it works | [Architecture](https://reme.agentscope.io/en/principles/architecture) · [Memory file system](https://reme.agentscope.io/en/principles/memory_fs) · [Index architecture](https://reme.agentscope.io/en/principles/indexes/overview) · [Context Agents](https://reme.agentscope.io/en/principles/context_agent) |
| Integrations and APIs | [CLI](https://reme.agentscope.io/en/guide/integration) · [MCP](https://reme.agentscope.io/en/guide/mcp) · [HTTP API](https://reme.agentscope.io/en/guide/http_api) · [Job API](https://reme.agentscope.io/en/guide/reference/jobs) |
| Files and memory | [Workspace and storage](https://reme.agentscope.io/en/guide/file_system) · [Read and edit memory files](https://reme.agentscope.io/en/guide/memory_files) · [Search memory](https://reme.agentscope.io/en/guide/memory_search) · [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python) |
| Context management | [Query context](https://reme.agentscope.io/en/guide/context) · [Capture sessions](https://reme.agentscope.io/en/guide/connector) · [Manage project memory](https://reme.agentscope.io/en/guide/project_memory) · [Manage Context Agents](https://reme.agentscope.io/en/guide/manage_agent) · [Reminders](https://reme.agentscope.io/en/guide/reminder) |
| Configuration and deployment | [Configuration files](https://reme.agentscope.io/en/guide/configuration) · [Model configuration](https://reme.agentscope.io/en/guide/model_config) · [Deploy the service](https://reme.agentscope.io/en/guide/deployment) · [Backup and recovery](https://reme.agentscope.io/en/guide/backup) · [Troubleshooting](https://reme.agentscope.io/en/guide/troubleshooting) |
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
