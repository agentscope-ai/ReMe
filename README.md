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
  <strong>ReMe: Memory Management Kit for Agents - Remember Me, Refine Me.</strong>
</p>

## 💡 What is ReMe?

AI assistants often lack a complete, up-to-date picture of your work. When you switch tools or start a new session, you may have to explain your preferences, past decisions, and project status all over again.

ReMe 5 builds a **Personal Context Layer** from the conversations and external data you authorize. Context Agents keep notes and summaries up to date so your assistant can pick up where you left off and your team can trace decisions back to their sources.

- **What it manages** ([Unified Context Layer](https://reme.agentscope.io/en/principles/context_agent)) — Built-in connectors read authorized Codex and Claude Code sessions. Screen capture is opt-in. Plugins can bring in OpenClaw logs, meeting notes, video transcripts, news, calendars, and GitHub activity.
- **How it operates** ([Memory Infrastructure · ReMeFS](https://reme.agentscope.io/en/principles/memory_fs)) — Building on ReMe 4’s *Memory as File* approach, ReMe 5 makes memory programmable. Agents use [Shell](https://reme.agentscope.io/en/guide/shell) commands and [Python](https://reme.agentscope.io/en/guide/python) code to read, search, analyze, and update Markdown files at `remefs://` paths.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe architecture: pluggable storage beneath remefs://, Shell and Python with rebuildable indexes, multi-source Connectors, active Context Agents, and shared access across AI agents.">

## ✨ Why ReMe?

| Dimension | Typical Memory Frameworks | ReMe |
| :--- | :--- | :--- |
| Interface | CRUD and search APIs | Shell commands & Python code over `remefs://` |
| Source of Truth | Vector or graph databases | Plain Markdown files with rebuildable indexes |
| Context Scope | Single-agent chat history | Cross-agent sessions and external feeds |
| Memory Updates | Explicit writes by the app | Proactive updates with citations and reminders |
| Storage | Backend-specific storage | Local-first VFS (files, SQLite, SSH/SFTP, custom) |

- **Memory as File, File as Memory.** Edit, back up, or move your agents’ [Markdown notes](https://reme.agentscope.io/en/guide/memory_files) directly. Add your own notes to an indexed memory directory so agents can find them by [text, tag, or link](https://reme.agentscope.io/en/guide/memory_search).
- **Programmable Memory.** Use [Shell](https://reme.agentscope.io/en/guide/shell) to find a passage by line number and [Python CodeAct](https://reme.agentscope.io/en/guide/python) to deduplicate tasks across notes. The same `remefs://` paths work [across storage backends](https://reme.agentscope.io/en/developers/plugins/storage_backend).
- **Cross-Agent, Cross-Session Context.** Claude Code, Codex, and OpenClaw can [query summaries](https://reme.agentscope.io/en/guide/context) in a shared workspace to check your preferences, review decisions, and resume work.
- **Domain-Specific Context Agents.** Use [plugins](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) to connect calendars, news feeds, or GitHub. [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) tracks markets, updates notes, and [creates reminders](https://reme.agentscope.io/en/guide/reminder) in your assistant’s inbox.

## 📰 Latest Updates

- **December 2026 · ReMe 5 released** — [From Memory Infrastructure to a Context Layer](https://reme.agentscope.io/en/blog/reme5).

## 🚀 Quick Start

### Installation

Use Python 3.11+ and ReMe 5 (`reme-ai` 0.5). [Download and extract the matching source](https://github.com/agentscope-ai/ReMe/archive/b1ce7acc9af47572e41a9cbf0e64518ea242b6e4.zip) or use an existing ReMe 5 checkout. Open two terminals in the directory containing `pyproject.toml`. In terminal 1, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core]"
```

Once PyPI offers 0.5 or later, follow the [installation guide](https://reme.agentscope.io/en/start/installation#install) to install or upgrade from PyPI.

### Start the ReMe Service

For the demo, start the **file service** in terminal 1 and leave it running. You can read and write notes, run Shell and Python, and query existing summaries without a model.

```bash
reme start config=file_system
```

To summarize new conversations automatically, stop the file service, [configure a model and grant access to session logs](https://reme.agentscope.io/en/start/quick_start_context), then start the **full service** instead.

```bash
reme start
```

### 5-Minute ReMe Demo

Monday’s task is to trace email 42. On Tuesday, that task is still open and you also need to test retries. In **terminal 2**, run `source .venv/bin/activate`, then combine both days’ tasks into a simulated session summary without duplicates.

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
| Files and memory | [Workspace and storage](https://reme.agentscope.io/en/guide/file_system) · [Read and edit notes](https://reme.agentscope.io/en/guide/memory_files) · [Search notes](https://reme.agentscope.io/en/guide/memory_search) · [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python) |
| Context management | [Query summaries](https://reme.agentscope.io/en/guide/context) · [Capture sessions](https://reme.agentscope.io/en/guide/connector) · [Bind project directories](https://reme.agentscope.io/en/guide/project_memory) · [Manage background agents](https://reme.agentscope.io/en/guide/manage_agent) · [Reminders](https://reme.agentscope.io/en/guide/reminder) |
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
