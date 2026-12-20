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
- **Context Agents for any domain.** Context Agents use past knowledge to interpret new events, update long-term memory and decide when to send a reminder. [Finance Watch](https://reme.agentscope.io/en/plugins/finance-watch), for example, tracks financial news and market movements. We welcome community contributions for other domains. → [Build your own Context Agent](https://reme.agentscope.io/en/plugins/domain_context_agent)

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

**Sample output**

```json
{
  "description": "Trace mail 42 and test retries with the same message ID.",
  "origin_path": "remefs://auto_memory/codex/mail-42/OVERVIEW.md",
  "harness": "codex",
  "session_id": "mail-42"
}
```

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

## 🧠 How ReMe Works

### ReMe File System

Agents use Linux-style shell commands and Python CodeAct to read and write memory in a shared `remefs://` workspace. Here’s how the mail example could look after ReMe processes a Codex session.

```text
remefs://
├── global/                       # Knowledge and preferences across projects
│   ├── OVERVIEW.md
│   └── preferences.md
├── project/                      # Project notes and decisions
│   ├── handoff.md
│   └── mailer/OVERVIEW.md
├── auto_memory/                  # Session summaries and next steps
│   └── codex/mail-42/OVERVIEW.md
└── resource/                     # Captured messages
    └── codex/mail-42.jsonl
```

Markdown files are the source of truth. ReMe can rebuild its indexes from the text, frontmatter and links in these files.

| File System CLI | What it does |
| --- | --- |
| `reme shell` | Browse files, match text with `rg` and combine commands with pipes. |
| `reme python` | Run sandboxed Python to process files and save results in one call. |
| `reme apply_patch` | Create, edit or delete text files with a patch. |
| `reme view_image` | Preview an image in the workspace. |
| `reme search` | Rank passages by keyword, filter notes by tag or combine both. |
| `reme list_tags` | List tags and count the files that use each one. |
| `reme update_frontmatter` | Update a Markdown note’s description or tags without changing its body. |
| `reme traverse` | Follow links from a note or find other notes that link to it. |
| `reme upload` | Copy a local file or directory into `remefs://`. |
| `reme download` | Copy a file or directory from `remefs://` to local disk. |

[File System](https://reme.agentscope.io/en/file_system) · [Shell](https://reme.agentscope.io/en/shell) · [Python CodeAct](https://reme.agentscope.io/en/python) · [Memory Search](https://reme.agentscope.io/en/memory_search)

### Unified Context Layer

The optional context layer turns authorized conversations into shared memory.

- **Watch.** [Harness Watchers](https://reme.agentscope.io/en/connector) save new messages from Codex, Claude Code and other connected harnesses under `resource/`.
- **Organize.** At the end of each turn, [Context Agents](https://reme.agentscope.io/en/context_agent) receive references to the saved lines. They update Markdown overviews with decisions, next steps and links to the evidence.
- **Recall.** In a new session, an agent can use `reme list_context` to find an overview, then open its `origin_path` to pick up where the previous agent left off.
- **Remind.** When a change needs your attention, authorized agents can send a [reminder](https://reme.agentscope.io/en/reminder) with supporting evidence to your personal assistant’s inbox.

The `default` preset includes three Context Agents, one for each [memory scope](https://reme.agentscope.io/en/memory).

| Context Agent | Scope | What it does |
| --- | --- | --- |
| `auto_memory` | Session | Summarizes progress and next steps so another agent can resume the task. |
| `auto-project` | Project | Combines decisions and open questions from sessions in mapped working directories. |
| `auto-dream` | Global | Records stable preferences across projects in `global/` and can send reminders. |

Run `reme manage_agent action=list` to check which agents you can manage and whether they are enabled.

### Share context across sessions

**Choose which logs to share with the model.** By default, `reme start` watches `~/.codex/sessions` and `~/.claude/projects` and sends selected content to the configured model. Follow the [configuration guide](https://reme.agentscope.io/en/configuration) to set your model, `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS`. For project memory, [map your working directories](https://reme.agentscope.io/en/context) to a project.

Restart ReMe if you changed the configuration. ReMe starts at the end of each log by default. Start a new conversation in a directory you authorized. Once ReMe has processed it, rerun the `reme list_context` command above.

A personal agent can also use `reme manage_reminder action=list status=pending` to check [pending reminders](https://reme.agentscope.io/en/reminder).

## 🤝 Community and Contributing

- **Report a bug or suggest a feature.** Check [GitHub Issues](https://github.com/agentscope-ai/ReMe/issues) for related discussions. If you open a new issue, include a small example and the behavior you expected.
- **Build a [Context Agent](https://reme.agentscope.io/en/plugins/domain_context_agent).** Decide which events in your domain are worth remembering and when to send a reminder. The optional [Finance Watch](https://reme.agentscope.io/en/plugins/finance-watch) plugin adds `finance_watch`, which tracks news and market changes, updates financial notes and sends reminders about important events.
- **Add a [Harness Connector](https://reme.agentscope.io/en/plugins/harness_connector).** Bring another agent’s session logs into ReMe so existing Context Agents can process them.
- **Improve the code or docs.** Follow the [contributing guide](https://reme.agentscope.io/en/contributing) to set up your environment, run checks and submit a pull request.

## Research and benchmarks

Coming soon.

## 📚 Documentation

| Task | Guides |
| --- | --- |
| Get started | [Quick Start](https://reme.agentscope.io/en/quick_start) · [Agent Integration](https://reme.agentscope.io/en/integration) |
| Work with memory files | [File System](https://reme.agentscope.io/en/file_system) · [Shell](https://reme.agentscope.io/en/shell) · [Python CodeAct](https://reme.agentscope.io/en/python) · [Memory Search](https://reme.agentscope.io/en/memory_search) |
| Share context across agents | [Session Capture](https://reme.agentscope.io/en/connector) · [Context Agents](https://reme.agentscope.io/en/context_agent) · [Shared Context](https://reme.agentscope.io/en/context) · [Reminders](https://reme.agentscope.io/en/reminder) |
| Run ReMe | [Configuration](https://reme.agentscope.io/en/configuration) · [Deployment](https://reme.agentscope.io/en/deployment) · [Command Reference](https://reme.agentscope.io/en/reference/jobs) |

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
