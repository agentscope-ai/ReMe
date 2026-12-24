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

**ReMe 5 builds on its memory infrastructure to give agents a unified context layer.**

- **[Memory infrastructure](https://reme.agentscope.io/en/principles/memory_fs)** — Agents use a Linux-style [Shell](https://reme.agentscope.io/en/guide/shell) and [Python CodeAct](https://reme.agentscope.io/en/guide/python) to read, write, search and batch process Markdown notes in the ReMe File System (ReMeFS).
- **[Unified context layer](https://reme.agentscope.io/en/principles/context_agent)** — Extensible data connectors bring in conversations and external data you authorize. Context Agents update notes and summaries, citing the original sources.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agents can read and write files in ReMeFS or query shared context. Context Agents check and update memory using authorized conversations, financial news from Auto Finance or video transcripts from a custom plugin. They send reminders when needed.">

## ✨ Why ReMe?

- **Memory as File, File as Memory.** Edit, back up or move your agents’ [Markdown notes](https://reme.agentscope.io/en/guide/memory_files). Add your own notes to the workspace so agents can find them by [text, tag or link](https://reme.agentscope.io/en/guide/memory_search).
- **Familiar tools for agents.** Use [Shell](https://reme.agentscope.io/en/guide/shell) to find the source text and [Python CodeAct](https://reme.agentscope.io/en/guide/python) to deduplicate tasks across notes. The same `remefs://` paths work [across storage backends](https://reme.agentscope.io/en/developers/plugins/storage_backend).
- **Collaboration across apps and sessions.** Claude Code can [read yesterday’s Codex session summary](https://reme.agentscope.io/en/guide/context) to see which causes of duplicate emails you ruled out and what to test next.
- **Context Agents for your domain.** [Connect your own data sources through plugins](https://reme.agentscope.io/en/developers/plugins/domain_context_agent). [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) can update release dates in your notes and [alert you](https://reme.agentscope.io/en/guide/reminder) if a delay affects Friday’s report.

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

In the `mail-42` demo, a Python script wrote two tasks to `SUMMARY.md`. With automatic summarization enabled, Context Agents can also update summaries from conversations you authorize. [`reme list_context`](https://reme.agentscope.io/en/guide/context) reads either kind of summary without calling a model.

### ReMe File System (ReMeFS)

In the `reme shell` demo, the [CLI](reme/reme.py) sends your script to the ReMe service. The [configured `shell` job](reme/builtin/config/file_system.yaml) calls [`ShellStep`](reme/steps/file_system/execution.py). Once the commands and paths pass permission checks, the [virtual shell](https://reme.agentscope.io/en/principles/shell_engine) runs the pipeline and redirects the output to `mon.md` and `tue.md`.

Python scripts and agents can read both Markdown notes using the same `remefs://` paths. Agents can [find passages by keyword, tag or link](https://reme.agentscope.io/en/guide/memory_search) and edit them with `reme apply_patch`. ReMe can rebuild every index from the files.

| Task | `reme` subcommands |
| --- | --- |
| Read and process notes in bulk | [`shell`](https://reme.agentscope.io/en/guide/shell) · [`python`](https://reme.agentscope.io/en/guide/python) |
| Find passages, list tags and follow links | [`search`](https://reme.agentscope.io/en/guide/reference/jobs#search) · [`list_tags`](https://reme.agentscope.io/en/guide/reference/jobs#list-tags) · [`traverse`](https://reme.agentscope.io/en/guide/reference/jobs#traverse) |
| Edit text, inspect or update front matter | [`apply_patch`](https://reme.agentscope.io/en/guide/reference/jobs#apply-patch) · [`list_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#list-frontmatter) · [`update_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#update-frontmatter) |
| Preview images and transfer files | [`view_image`](https://reme.agentscope.io/en/guide/reference/jobs#view-image) · [`upload`](https://reme.agentscope.io/en/guide/reference/jobs#upload) · [`download`](https://reme.agentscope.io/en/guide/reference/jobs#download) |

### Unified Context Layer

Take Tuesday’s new task, `TODO test retries`. Suppose you record two tests in one Codex session. When you retry with the same message ID, the recipient gets one email. After a service restart, the same test delivers two.

1. **Capture the evidence.** [Data connectors](https://reme.agentscope.io/en/guide/connector) save new messages from authorized sessions under `remefs://resource/`. [Plugins](https://reme.agentscope.io/en/developers/plugins/) can connect other sources.
2. **Revise the conclusion.** A [Context Agent](https://reme.agentscope.io/en/principles/context_agent) compares both tests and updates the summary to say that deduplication works within one process but fails after a restart. The notes retain the original file paths and line numbers.
3. **Resume in another session.** Claude Code reads the summary in the same workspace, follows the references to verify the tests and checks whether the deduplication records survive a restart.

| Built-in Context Agent | Scope | Example of what to remember |
| --- | --- | --- |
| `auto_memory` | Session | Reproduced duplicate delivery after a restart. Check the deduplication records next. |
| `auto-project` | [Mapped project](https://reme.agentscope.io/en/guide/project_memory) | The team decided to fix duplicate delivery before increasing the retry limit. |
| `auto-dream` | Global | The user asked for all future test reports to start with the conclusion. |

[Summarize conversations automatically](https://reme.agentscope.io/en/start/quick_start_context) · [Check agent progress](https://reme.agentscope.io/en/guide/manage_agent#status) · [View pending reminders](https://reme.agentscope.io/en/guide/reminder) · [Troubleshoot capture](https://reme.agentscope.io/en/guide/connector#check)

## 🤝 Community and Contributing

Help more agents share context by connecting ReMe to new data sources and storage systems.

| Contribution | What you can build |
| --- | --- |
| [Context Agent](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) | Update finance or research notes and flag key changes. See [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance). |
| [Data Connector](https://reme.agentscope.io/en/developers/plugins/harness_connector) | Import session logs from other agent harnesses or connect [external data sources](https://reme.agentscope.io/en/developers/plugins/domain_context_agent#adapt). |
| [Storage Backend](https://reme.agentscope.io/en/developers/plugins/storage_backend) | Connect ReMeFS to a database, object store or enterprise document system. |

We also welcome contributions to ReMe’s core features, performance, tests and documentation.

[Open an issue](https://github.com/agentscope-ai/ReMe/issues/new/choose) · [Developer guide](https://reme.agentscope.io/en/developers) · [Contributing](CONTRIBUTING.md)

## 📊 Benchmarks & Research

| Area | Resources |
| --- | --- |
| Overview | [Benchmarks and papers](https://reme.agentscope.io/en/research) |
| Research papers | [Remember Me, Refine Me](https://reme.agentscope.io/en/research/papers/reme) · [ExpG](https://reme.agentscope.io/en/research/papers/expg) · [HoMe](https://reme.agentscope.io/en/research/papers/home) |
| Long-term memory | [LongMemEval](https://reme.agentscope.io/en/research/benchmarks/longmemeval) · [BEAM](https://reme.agentscope.io/en/research/benchmarks/beam) |
| Multimodal memory | [MemLens](https://reme.agentscope.io/en/research/benchmarks/memlens) · [MobileMem-Omni](https://reme.agentscope.io/en/research/benchmarks/mobilemem) |
| Proactive assistance | [π-Bench](https://reme.agentscope.io/en/research/benchmarks/pibench) |
| File system performance | [Shell benchmarks](https://reme.agentscope.io/en/research/performance) · [Reproduce](https://reme.agentscope.io/en/research/performance#reproduce) |

## 📚 Documentation

| Section | Key pages |
| --- | --- |
| Quick Start | [Install and run ReMe](https://reme.agentscope.io/en/start/installation) · [Explore memory](https://reme.agentscope.io/en/start/quick_start) · [Connect your agent](https://reme.agentscope.io/en/start/quick_start_agent) · [Explore context](https://reme.agentscope.io/en/start/quick_start_context) |
| How it works | [Architecture](https://reme.agentscope.io/en/principles/architecture) · [Memory file system](https://reme.agentscope.io/en/principles/memory_fs) · [Index architecture](https://reme.agentscope.io/en/principles/indexes/overview) · [Context Agents](https://reme.agentscope.io/en/principles/context_agent) |
| Guides | [CLI](https://reme.agentscope.io/en/guide/integration) · [MCP](https://reme.agentscope.io/en/guide/mcp) · [HTTP API](https://reme.agentscope.io/en/guide/http_api) · [Job API](https://reme.agentscope.io/en/guide/reference/jobs) |
| Working with memory | [Read and edit memory files](https://reme.agentscope.io/en/guide/memory_files) · [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python) · [Search memory](https://reme.agentscope.io/en/guide/memory_search) |
| Using context | [Capture sessions](https://reme.agentscope.io/en/guide/connector) · [Query context](https://reme.agentscope.io/en/guide/context) · [Manage project memory](https://reme.agentscope.io/en/guide/project_memory) · [Reminders](https://reme.agentscope.io/en/guide/reminder) |
| Configuration and deployment | [Configuration files](https://reme.agentscope.io/en/guide/configuration) · [Model configuration](https://reme.agentscope.io/en/guide/model_config) · [Deploy the service](https://reme.agentscope.io/en/guide/deployment) · [Backup and recovery](https://reme.agentscope.io/en/guide/backup) · [Troubleshooting](https://reme.agentscope.io/en/guide/troubleshooting) |
| Developers | [Run your first plugin](https://reme.agentscope.io/en/developers/plugins/) · [Custom Jobs and Steps](https://reme.agentscope.io/en/developers/plugins/job_step) · [Test and package a plugin](https://reme.agentscope.io/en/developers/plugins/testing) |
| Prompts | [Agent templates](https://reme.agentscope.io/en/prompts) · [Built-in skills](https://reme.agentscope.io/en/prompts/skills) · [Tool descriptions](https://reme.agentscope.io/en/prompts#tool/shell) |
| Blog | [ReMe 5 — From Memory Infrastructure to a Context Layer](https://reme.agentscope.io/en/blog/reme5) |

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
