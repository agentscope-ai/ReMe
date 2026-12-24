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
  <strong>Local-first memory infrastructure and a unified context layer for AI agents</strong>
</p>

## What is ReMe?

**ReMe 5 builds an open, unified context layer on top of its memory infrastructure.** Extensible data connectors bring in conversations and updates from your own data sources. ReMe keeps this context current so agents in different applications can share memory and knowledge.

**[Memory infrastructure](https://reme.agentscope.io/en/principles/memory_fs)** centers on the ReMe File System (ReMeFS) and a Linux-style [Shell](https://reme.agentscope.io/en/guide/shell). Agents can use familiar commands to create, find, edit and delete Markdown notes. With [Python CodeAct](https://reme.agentscope.io/en/guide/python), they can also write scripts to extend Shell pipelines.

**[The unified context layer](https://reme.agentscope.io/en/principles/context_agent)** runs on ReMeFS. Built-in Context Agents use conversations you authorize to track project progress, key decisions and long-term preferences. Plugins can bring in financial news, video transcripts and other sources. Domain-specific Context Agents use that information to keep notes and summaries up to date. Across apps and sessions, agents can share these records and trace conclusions back to their sources.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agents can read and write files in ReMeFS or query shared context. Context Agents check and update memory using authorized conversations, financial news from Auto Finance or video transcripts from a custom plugin. They send reminders when needed.">

## Why ReMe?

- **Memory as File, File as Memory.** You can edit, back up and move the [Markdown notes](https://reme.agentscope.io/en/guide/memory_files) your agents write. Add your own Markdown files to a notes directory in the workspace, and agents can find them by [text, tag or link](https://reme.agentscope.io/en/guide/memory_search). ReMe can rebuild the indexes from the files.
- **Familiar file operations for agents.** Agents can use [Shell](https://reme.agentscope.io/en/guide/shell) pipelines to locate the original text. With [Python CodeAct](https://reme.agentscope.io/en/guide/python), they can collect tasks from several notes, remove duplicates and save the results in one sandboxed call. The same `remefs://` paths work with local directories, SQLite, SSH/SFTP and [custom storage backends](https://reme.agentscope.io/en/developers/plugins/storage_backend).
- **Collaboration across apps and sessions.** Yesterday you used Codex to investigate duplicate emails. Today Claude Code can pick up where Codex left off. It can [read the project summary](https://reme.agentscope.io/en/guide/context) in the same ReMe workspace, see which causes you ruled out and what to test next, and follow citations back to the original conversation.
- **Context Agents for your domain.** [Connect your own data sources through plugins](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) so a Context Agent can use existing notes to decide which changes matter. For example, if an economic data release is delayed, [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) can update the release date in your notes. If the delay affects a report due Friday, it can send a reminder with supporting evidence to your personal assistant’s [inbox](https://reme.agentscope.io/en/guide/reminder).

## 📰 Latest Updates

- **December 2026 · ReMe 5 released** — [From Memory Infrastructure to a Context Layer](https://reme.agentscope.io/en/blog/reme5).

## 🚀 Quick Start

### Installation

Requires Python 3.11+.

**Install with pip**

```bash
python -m pip install "reme-ai[core]"
```

**Install from source**

An editable install uses the pinned `reme-engine` package. You can edit Python code without rebuilding Rust.

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

If you also changed the Rust engine, install Rust 1.100.1 and a system linker, then replace the last command with `python -m pip install ./rust -e ".[core]"` to build the engine and install `reme-ai` together.

### Start the ReMe Service

Start the service in your first terminal and leave it running. By default, ReMe listens on `127.0.0.1:2333` and stores notes as local files in the `.reme/` workspace under the current directory.

The [context layer](https://reme.agentscope.io/en/start/quick_start_context) is enabled by default. It watches [session log directories for connected harnesses](https://reme.agentscope.io/en/guide/connector) and uses a model to summarize new conversations. Before starting, [configure the model and confirm which directories ReMe can read](https://reme.agentscope.io/en/guide/configuration).

```bash
reme start

# Set a custom port and workspace, and store notes in SQLite
# reme start \
#   service.port=2444 \
#   workspace_dir=.reme-demo \
#   components.storage.sqlite.backend=sqlite \
#   components.file_system.default.storage=sqlite

# File service only
# reme start config=file_system
```

### 5-Minute ReMe Demo

Open a second terminal in the same Python environment. If you used the custom port above, add `port=2444` to each command, for example `reme health_check port=2444`.

**[`reme shell`](https://reme.agentscope.io/en/guide/reference/jobs#shell) — Write two notes and find their tasks**

```bash
reme shell <<'SH'
mkdir -p remefs://project/mailer
for file in mon.md tue.md; do
  echo 'TODO trace mail 42' > "remefs://project/mailer/$file"
done
echo 'TODO test retries' >> remefs://project/mailer/tue.md
grep -rn '^TODO ' remefs://project/mailer | head -n 5
SH
```

**Output**

```text
remefs://project/mailer/mon.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:1:TODO trace mail 42
remefs://project/mailer/tue.md:2:TODO test retries
```

**[`reme python`](https://reme.agentscope.io/en/guide/reference/jobs#python) — Print the two unique tasks**

```bash
reme python <<'PY'
root = "remefs://project/mailer"
mon = f"{root}/mon.md"
tue = f"{root}/tue.md"
hits = reme.grep("-h", "^TODO ", mon, tue)
tasks = set(hits.splitlines())
for task in sorted(tasks):
    print(task)
PY
```

**Output**

```text
TODO test retries
TODO trace mail 42
```

**[`reme list_context`](https://reme.agentscope.io/en/guide/reference/jobs#list-context) — Read the most recently updated session summary**

With `reme start` running, complete a turn in an authorized harness and wait for ReMe to generate the summary.

```bash
reme list_context type=session limit=1
```

**Sample session entry** (`session.items[0]`)

```json
{
  "summary": "Trace mail 42 and test retries.",
  "path": "remefs://session/codex/mail-42",
  "harness": "codex",
  "session_id": "mail-42"
}
```

## 🤝 Connect Your Agent to ReMe

Keep the ReMe service running and install the [`reme-cli` skill](reme/builtin/skills/reme-cli/SKILL.md) in your harness. Your agent can then run ReMe CLI commands through Bash or another terminal tool to read and write notes and look up context.

| Harness (official setup guide) | How to install `reme-cli` |
| --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | Save the file at `.agents/skills/reme-cli/SKILL.md` relative to the project root. |
| [Claude Code](https://code.claude.com/docs/en/skills) | Save the file at `.claude/skills/reme-cli/SKILL.md` relative to the project root. |
| [QwenPaw](https://qwenpaw.agentscope.io/docs/skills/?lang=en) | Run `qwenpaw skills install` to install and enable the skill in the target agent’s workspace. |

Start a new session and ask your agent to use `reme-cli` to run [`reme health_check`](https://reme.agentscope.io/en/guide/reference/jobs#health-check). Once it returns `healthy`, ask about the notes from the demo.

> Use ReMe to read `mon.md` and `tue.md` in `remefs://project/mailer/`. Which task appears in both notes? Quote the task and give both file paths and line numbers.

The agent should find `TODO trace mail 42` on line 1 of both notes.

[Install and verify the skill](https://reme.agentscope.io/en/start/quick_start_agent#skill) · [CLI](https://reme.agentscope.io/en/guide/integration) · [MCP](https://reme.agentscope.io/en/guide/mcp) · [HTTP API](https://reme.agentscope.io/en/guide/http_api)

## 🧠 How ReMe Works

When an agent investigates why message 42 arrived twice, it can read the test results in **ReMeFS**. The next agent can start with a summary from the **unified context layer** and check the evidence in the same files.

### ReMe File System (ReMeFS)

ReMe stores notes as Markdown files. An agent can [find notes by keyword, tag or link](https://reme.agentscope.io/en/guide/memory_search), then use the returned `remefs://` paths to read the original text or edit it with `reme apply_patch`. ReMe can rebuild every index from the files.

| Task | `reme` subcommands |
| --- | --- |
| Read and process notes in bulk | [`shell`](https://reme.agentscope.io/en/guide/shell) · [`python`](https://reme.agentscope.io/en/guide/python) |
| Find passages, list tags and follow links | [`search`](https://reme.agentscope.io/en/guide/reference/jobs#search) · [`list_tags`](https://reme.agentscope.io/en/guide/reference/jobs#list-tags) · [`traverse`](https://reme.agentscope.io/en/guide/reference/jobs#traverse) |
| Edit text, inspect or update front matter | [`apply_patch`](https://reme.agentscope.io/en/guide/reference/jobs#apply-patch) · [`list_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#list-frontmatter) · [`update_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#update-frontmatter) |
| Preview images and transfer files | [`view_image`](https://reme.agentscope.io/en/guide/reference/jobs#view-image) · [`upload`](https://reme.agentscope.io/en/guide/reference/jobs#upload) · [`download`](https://reme.agentscope.io/en/guide/reference/jobs#download) |

In the `reme shell` demo, the [CLI](reme/reme.py) sends the script to the ReMe service. The service uses the [`shell` configuration](reme/builtin/config/file_system.yaml) to call [`ShellStep`](reme/steps/file_system/execution.py). Once the commands and paths pass permission checks, the [virtual shell](https://reme.agentscope.io/en/principles/shell_engine) runs the pipeline. As `grep` finds tasks, `head` can stop the search after five matches.

### Unified Context Layer

Yesterday, Codex retried sending an email with the same message ID. The recipient got one copy. Today, after a service restart, the same test delivered two copies. When Claude Code takes over, how does it know when deduplication works?

1. **Capture the evidence.** [Data connectors](https://reme.agentscope.io/en/guide/connector) save new messages from authorized Codex and Claude Code sessions under `remefs://resource/`. [Plugins](https://reme.agentscope.io/en/developers/plugins/) can connect other sources.
2. **Revise the conclusion.** A [Context Agent](https://reme.agentscope.io/en/principles/context_agent) compares new evidence with existing notes. It revises the conclusion to “Deduplication works within a single process but fails after a restart.” It updates `SUMMARY.md` and related notes as needed, keeping the original file paths and line numbers for verification.
3. **Resume in another session.** Claude Code connects to the same ReMe workspace and runs [`reme list_context`](https://reme.agentscope.io/en/guide/context) to read the summaries it can access. It can follow the references in the notes to check the original messages.

| Built-in Context Agent | Scope | Example of what to remember |
| --- | --- | --- |
| `auto_memory` | Session | Reproduced duplicate delivery after a restart. Check the deduplication records next. |
| `auto-project` | [Mapped project](https://reme.agentscope.io/en/guide/project_memory) | The team decided to fix duplicate delivery before increasing the retry limit. |
| `auto-dream` | Global | The user asked for all future test reports to start with the conclusion. |

For the demo session `mail-42`, look up the summary by `harness` and `session_id`, then pass the returned `path` to `list_frontmatter` to find related notes. Substitute the values from your own session.

```bash
reme list_context harness=codex session_id=mail-42
reme list_frontmatter path=remefs://session/codex/mail-42
```

**Reading existing summaries requires no model.** Each `summary` contains the nonempty body of a `SUMMARY.md` file. To organize new conversations automatically, [configure a model and authorize access to session logs](https://reme.agentscope.io/en/start/quick_start_context). By default, capture starts at the end of each log, so complete a new turn after starting ReMe.

[Check agent progress](https://reme.agentscope.io/en/guide/manage_agent#status) · [View pending reminders](https://reme.agentscope.io/en/guide/reminder) · [Troubleshoot capture](https://reme.agentscope.io/en/guide/connector#check)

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
