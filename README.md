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

ReMe is an open-source memory system for AI agents. Suppose you investigated a mail timeout yesterday. When you ask “Should I resend it?” today, your agent needs yesterday’s notes and any new delivery evidence.

The **[ReMe File System](https://reme.agentscope.io/en/guide/file_system)** lets you and your agent work on the same notes. By default, they are local Markdown files. Open them directly, search for a message ID with Shell or combine records with Python.

The **[context layer](https://reme.agentscope.io/en/guide/context)** keeps those notes up to date using authorized conversations. When the server confirms acceptance, the agent can change “consider a retry” to “check delivery first” and preserve the evidence. Plugins can add sources such as news and calendars.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="ReMe captures session logs, indexes shared context and sends reminders. Agents work with memory files through shell commands and Python.">

## Why ReMe?

- **A unified, centralized context layer.** Agents share session summaries, project decisions and long-term preferences across sessions. When a change calls for your decision, ReMe can send a reminder with supporting evidence to your personal assistant’s inbox. → [Shared context](https://reme.agentscope.io/en/guide/context) · [Proactive reminders](https://reme.agentscope.io/en/guide/reminder)
- **A file system agents already know how to use.** Agents can find evidence with Linux-style shell commands and pipelines. With Python CodeAct, they can write custom logic to search across files, remove duplicates and summarize the results in one sandboxed call. → [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python)
- **Memory as File, File as Memory.** Markdown holds the memory, and YAML frontmatter stores summaries and tags. ReMe can rebuild its BM25 index, tag index and link graph from these files. Search results point to specific lines in notes, and session overviews trace back to captured conversations. → [Memory search](https://reme.agentscope.io/en/guide/memory_search) · [Session capture](https://reme.agentscope.io/en/guide/connector)
- **Context Agents for any domain.** Context Agents use past knowledge to interpret new events, update long-term memory and decide when to send a reminder. [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance), for example, tracks financial news and market movements. We welcome community contributions for other domains. → [Build your own Context Agent](https://reme.agentscope.io/en/developers/plugins/domain_context_agent)

## 📰 Latest Updates

- **December 2026 · ReMe 5 released** — [How ReMe turns memory files into shared context](https://reme.agentscope.io/en/blog/reme5).

## 🚀 Quick Start

### Installation

Requires Python 3.11+.

**Install from pip**

```bash
python -m pip install "reme-ai[core]"
```

**Install from source**

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
python -m pip install -e ".[core]"
```

### Start ReMe Service

Choose one command in your first terminal and leave it running. For a first try, start with the first row.

| Goal | Command | What you need |
| --- | --- | --- |
| [Write notes, find tasks and remove duplicates](https://reme.agentscope.io/en/start/quick_start) | `reme start config=file_system workspace_dir=.reme-shell-demo/mailer` | No model or session collection. Run the first two examples |
| [Organize context automatically](https://reme.agentscope.io/en/start/quick_start_context) | `reme start` | [Configure the model and authorized directories](https://reme.agentscope.io/en/guide/configuration). By default ReMe watches new Codex and Claude Code messages and sends selected content to the model |

The first command uses the same separate demo workspace as the quick start. To change the port, append `service.port=2444`.

### 5-Minute ReMe Demo

Open a second terminal in the same Python environment. The ReMe CLI defaults to `127.0.0.1:2333`. For the custom service above, add `host=127.0.0.1 port=2444` to each command.

**[`reme shell`](https://reme.agentscope.io/en/guide/reference/jobs#shell) — Write two notes and find their tasks**

Create the two notes. Existing files are left untouched.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
mkdir -p "$dir"
[ -f "$dir/mon.md" ] || printf '%s\n' \
  'Mail 42 arrived twice after a timeout.' \
  'TODO trace message 42' | tee --create-only "$dir/mon.md"
[ -f "$dir/tue.md" ] || printf '%s\n' \
  'The server accepted mail 42 before the client timed out.' \
  'TODO trace message 42' \
  'TODO test retry with the same message ID' | tee --create-only "$dir/tue.md"
SH
```

Find the tasks from both days.

```bash
reme shell <<'SH'
dir=remefs://project/mailer
grep -n '^TODO ' "$dir"/*.md |
  sed "s|$dir/||" | sort
SH
```

**Output**

```text
mon.md:2:TODO trace message 42
tue.md:2:TODO trace message 42
tue.md:3:TODO test retry with the same message ID
```

**[`reme python`](https://reme.agentscope.io/en/guide/reference/jobs#python) — Print the two unique tasks**

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
tasks = sorted({hit.text.strip() for hit in notes})
print("\n".join(tasks))
PY
```

**Output**

```text
TODO test retry with the same message ID
TODO trace message 42
```

The same `TODO trace message 42` occurs twice. Shell found three lines. Python printed two distinct tasks and left the files unchanged.

**The third example requires the context layer.** The two notes you just wrote do not create a session summary. With the default preset running, complete a conversation in an authorized client. Query it after processing. Your result will reflect your conversation.

**[`reme list_context`](https://reme.agentscope.io/en/guide/reference/jobs#list-context) — Check the latest session**

```bash
reme list_context type=session limit=1
```

**Sample session entry** (`session.items[0]`)

```json
{
  "summary": "Trace mail 42 and test retries with the same message ID.",
  "path": "remefs://session/codex/mail-42",
  "harness": "codex",
  "session_id": "mail-42"
}
```

See [how to edit notes with `reme apply_patch`](https://reme.agentscope.io/en/guide/memory_files#patch) or [how to find and verify a session overview](https://reme.agentscope.io/en/guide/context).

<details>
<summary>Change storage backends and keep the same remefs:// paths</summary>

ReMe stores files locally by default. SSH, SFTP and SQLite are also built in. Other databases require a custom storage adapter. Switching backends does not migrate existing files. To try SQLite, stop the current service, start an empty workspace and repeat the shell and Python examples.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[Storage backends and permissions](https://reme.agentscope.io/en/guide/file_system) · [Add a storage backend](https://reme.agentscope.io/en/developers/plugins/storage_backend) · [Docker deployment and backups](https://reme.agentscope.io/en/guide/deployment)

</details>

## 🤝 Use ReMe with Your Agent

Keep ReMe running and save the [ReMe CLI Skill](reme/builtin/skills/reme-cli/SKILL.md) as `reme-cli/SKILL.md` in your agent’s skills directory. Run [`reme health_check`](https://reme.agentscope.io/en/guide/reference/jobs#health-check) in the agent’s terminal. If it returns `healthy`, the agent can use the ReMe CLI.

After the demo, try this in a new session.

> Use ReMe to inspect the notes in `remefs://project/mailer/`. Which task appears in both `mon.md` and `tue.md`? Cite the file paths and line numbers.

[Skill setup](https://reme.agentscope.io/en/guide/integration) · [HTTP and MCP](https://reme.agentscope.io/en/guide/integration#http-api) · [File transfers](https://reme.agentscope.io/en/guide/integration#file-transfers)

## 🧠 How ReMe Works

### ReMe File System

Use the `remefs://` paths returned by `search` and `traverse` directly in [Shell](https://reme.agentscope.io/en/guide/shell), [Python CodeAct](https://reme.agentscope.io/en/guide/python) and `apply_patch`. Markdown is the source of truth. ReMe rebuilds its [search, tag and link indexes](https://reme.agentscope.io/en/guide/memory_search) from the files.

The [virtual shell](https://reme.agentscope.io/en/principles/shell_engine) parses scripts into syntax trees and checks commands and paths before running a pipeline. Rust streams data on demand, so `head` can stop upstream work once it has enough results.

| File System CLI | What it does |
| --- | --- |
| [`reme shell`](https://reme.agentscope.io/en/guide/reference/jobs#shell) | Browse files, match text with `rg` and combine commands with pipes. |
| [`reme python`](https://reme.agentscope.io/en/guide/reference/jobs#python) | Run sandboxed Python to process files and save results in one call. |
| [`reme apply_patch`](https://reme.agentscope.io/en/guide/reference/jobs#apply-patch) | Create, edit or delete text files with a patch. |
| [`reme view_image`](https://reme.agentscope.io/en/guide/reference/jobs#view-image) | Preview an image in the workspace. |
| [`reme search`](https://reme.agentscope.io/en/guide/reference/jobs#search) | Rank passages by keyword, filter notes by tag or combine both. |
| [`reme list_tags`](https://reme.agentscope.io/en/guide/reference/jobs#list-tags) | List tags and count the files that use each one. |
| [`reme list_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#list-frontmatter) | List filenames, `remefs://` paths and complete YAML front matter for a Markdown file or directory. |
| [`reme update_frontmatter`](https://reme.agentscope.io/en/guide/reference/jobs#update-frontmatter) | Set a custom Markdown front matter field while preserving the body. |
| [`reme traverse`](https://reme.agentscope.io/en/guide/reference/jobs#traverse) | Follow links from a note or find other notes that link to it. |
| [`reme upload`](https://reme.agentscope.io/en/guide/reference/jobs#upload) | Copy a local file or directory into `remefs://`. |
| [`reme download`](https://reme.agentscope.io/en/guide/reference/jobs#download) | Copy a file or directory from `remefs://` to local disk. |

[Design and architecture](https://reme.agentscope.io/en/principles/architecture) · [Jobs and permissions](https://reme.agentscope.io/en/guide/runtime) · [All commands and parameters](https://reme.agentscope.io/en/guide/reference/jobs)

### Unified Context Layer

The optional context layer turns authorized conversations into shared memory.

- **Watch.** [Harness Watchers](https://reme.agentscope.io/en/guide/connector) save new messages from Codex, Claude Code and other connected harnesses under `resource/`.
- **Organize.** At the end of each turn, [Context Agents](https://reme.agentscope.io/en/principles/context_agent) receive references to the saved lines. They update Markdown overviews with decisions, next steps and links to the evidence.
- **Recall.** Use [`reme list_context`](https://reme.agentscope.io/en/guide/reference/jobs#list-context) to read `summary` directly. Pass `path` to `list_frontmatter` for related topics and evidence.
- **Remind.** When a change needs your attention, authorized agents can send a [reminder](https://reme.agentscope.io/en/guide/reminder) with supporting evidence to your personal assistant’s inbox.

The `default` preset includes three Context Agents, one for each [memory scope](https://reme.agentscope.io/en/principles/memory).

| Context Agent | Scope | What it does |
| --- | --- | --- |
| `auto_memory` | Session | Summarizes progress and next steps so another agent can resume the task. |
| `auto-project` | Project | Combines decisions and open questions from sessions in mapped working directories. |
| `auto-dream` | Global | Records stable preferences across projects in `global/` and can send reminders. |

Run [`reme manage_agent action=list`](https://reme.agentscope.io/en/guide/reference/jobs#manage-agent) to check which agents you can manage and whether they are enabled.

### Share context across sessions

1. [Choose the session logs](https://reme.agentscope.io/en/guide/configuration). Set `REME_CODEX_SESSIONS` or `REME_CLAUDE_PROJECTS` to change the directories ReMe watches. For project memory, [map working directories to a project](https://reme.agentscope.io/en/guide/context).
2. Restart ReMe after changing the configuration. [New watchers start at the end of each log](https://reme.agentscope.io/en/guide/connector), so complete a new turn in Codex or Claude Code after startup.
3. Run [`reme list_context type=session limit=1`](https://reme.agentscope.io/en/guide/reference/jobs#list-context). If the session or its overview is missing, [check collection and processing](https://reme.agentscope.io/en/guide/troubleshooting).

A personal agent can also use [`reme manage_reminder action=list status=pending`](https://reme.agentscope.io/en/guide/reference/jobs#manage-reminder) to check [pending reminders](https://reme.agentscope.io/en/guide/reminder).

### Trace a command through the code

Follow the command name from the [CLI entry](https://github.com/agentscope-ai/ReMe/blob/main/reme/reme.py) to `shell:` in the [file system preset](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/file_system.yaml), then inspect the [Shell step](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/file_system/execution.py). Shell is built in. To add a data source, read the [developer overview](https://reme.agentscope.io/en/developers) and [run a plugin](https://reme.agentscope.io/en/developers/plugins/).

## 🤝 Community and Contributing

Know a domain well or use a coding assistant that ReMe doesn’t support yet? We’d love your help with either of these projects.

| What you can build | Where to start |
| --- | --- |
| [A domain Context Agent](https://reme.agentscope.io/en/developers/plugins/domain_context_agent) | Track revisions to a paper, update the affected research notes and notify the reader only when a key finding changes. See how [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) handles incoming events. |
| [A Harness Connector](https://reme.agentscope.io/en/developers/plugins/harness_connector) | Bring in sessions from a coding assistant you use. Start with two synthetic turns, append one more and restart ReMe. Check that each turn appears exactly once. |

New here? [Report a bug or suggest a feature](https://github.com/agentscope-ai/ReMe/issues), add a test or improve a documentation example. The [contributing guide](CONTRIBUTING.md) also covers storage, search, Shell and benchmarks, with checks for each.

## ReMe Shell benchmarks

- For a single note from 128 B to 16 KiB, median read time stayed below **1 ms** on both ReMe backends.
- Searching **4 notes** of 1 KiB each with `rg` took **27% less time on Local** and **34% less on SQLite** than in Bash. At **16 notes**, Local nearly matched Bash and SQLite took **12% less time**.
- Based on median times, Local and SQLite reached **75%** and **87%** of Bash’s search speed across **32 notes**, respectively.

ReMe Local and SQLite matched Bash on **22/22** scripts. Each task ran 100 times after warm-up in persistent Linux processes.

| Small files (median, ms) | Bash | ReMe Local | ReMe SQLite |
| --- | ---: | ---: | ---: |
| Read 1 KiB | 0.51 | 0.81 | 0.82 |
| Read 16 KiB | 0.50 | 0.93 | 0.94 |
| Read 32 KiB | 0.52 | 1.06 | 1.08 |
| Read 64 KiB | 0.58 | 1.32 | 1.28 |
| Search 4 × 1 KiB with rg | 3.74 | 2.72 | 2.48 |
| Search 16 × 1 KiB with rg | 3.78 | 3.74 | 3.34 |
| Search 32 × 1 KiB with rg | 3.87 | 5.13 | 4.44 |
| Search 64 × 1 KiB with rg | 4.00 | 8.40 | 7.01 |

[All 13 tasks, P95 and raw samples](benchmark/performance/README.md) · [Reproduce](benchmark/performance/README.md#reproduce)

## 📚 Documentation

| Task | Guides |
| --- | --- |
| Get started | [What is ReMe?](https://reme.agentscope.io/en/start/introduction) · [Quick start](https://reme.agentscope.io/en/start/quick_start) · [Architecture](https://reme.agentscope.io/en/principles/architecture) · [Configuration](https://reme.agentscope.io/en/guide/configuration) |
| Work with files | [File system](https://reme.agentscope.io/en/guide/file_system) · [Shell](https://reme.agentscope.io/en/guide/shell) · [Python CodeAct](https://reme.agentscope.io/en/guide/python) · [Memory search](https://reme.agentscope.io/en/guide/memory_search) |
| Indexes | [Full text](https://reme.agentscope.io/en/principles/indexes/full_text) · [Tags](https://reme.agentscope.io/en/principles/indexes/tags) · [Link graph](https://reme.agentscope.io/en/principles/indexes/links) · [Context](https://reme.agentscope.io/en/principles/indexes/context) |
| Share context | [Session capture](https://reme.agentscope.io/en/guide/connector) · [Context Agents](https://reme.agentscope.io/en/principles/context_agent) · [Memory scopes](https://reme.agentscope.io/en/principles/memory) · [Shared context](https://reme.agentscope.io/en/guide/context) · [Reminders](https://reme.agentscope.io/en/guide/reminder) |
| Connect and extend | [Agent integration](https://reme.agentscope.io/en/guide/integration) · [Developer overview](https://reme.agentscope.io/en/developers) · [Auto Finance](https://reme.agentscope.io/en/developers/plugins/auto-finance) · [Contributing](CONTRIBUTING.md) |
| Look up an API | [Commands and parameters](https://reme.agentscope.io/en/guide/reference/jobs) · [Built-in Skills](https://reme.agentscope.io/en/prompts/skills) · [HTTP and MCP](https://reme.agentscope.io/en/guide/integration#http-api) |
| Run ReMe | [Deployment and recovery](https://reme.agentscope.io/en/guide/deployment) · [Troubleshooting](https://reme.agentscope.io/en/guide/troubleshooting) |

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
