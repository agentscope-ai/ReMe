<h1 align="center">
  <img src="docs/figure/reme_logo.svg" width="38%" alt="ReMe" style="margin-inline: auto">
</h1>

<p align="center">
  <strong>ReMe · A memory file system and context layer for AI agents</strong><br>
  <em>Memory as File, File as Memory</em>
</p>

<p align="center">
  <a href="./README_ZH.md">简体中文</a> · <a href="#quick-start">Quick start</a> · <a href="#share-context-across-sessions">Shared context</a> · <a href="https://reme.agentscope.io/en/">Docs</a> · <a href="https://reme.agentscope.io/en/blog/">Blog</a> · <a href="https://github.com/agentscope-ai/ReMe/issues">Issues</a>
</p>

<p align="center">
  <code>Python 3.11+</code> <a href="https://pypi.org/project/reme-ai/"><code>reme-ai</code></a> <a href="./LICENSE"><code>Apache&nbsp;2.0</code></a>
</p>

**ReMe is an open-source, local-first memory system for AI agents.** Memory lives in Markdown files you can edit. Agents can work with those files using shell commands and Python, or let a Context Agent maintain notes from authorized sessions.

Investigated a duplicate email with Codex yesterday? Today, Claude Code can read the handoff and check the original evidence before changing the retry policy.

<img src="docs/figure/reme-overview-animated.svg" width="100%" alt="Agents can work directly with files through the CLI or MCP. The optional Context Layer turns session logs into shared memory in the same ReMe file system.">

## Why ReMe?

- **Trace decisions to their sources.** A project decision can live in `remefs://project/mailer/OVERVIEW.md`. Put existing Markdown in `daily/` or `digest/` to make it [searchable](https://reme.agentscope.io/en/memory_search). ReMe can rebuild the BM25 index, tag index and link graph from the files.
- **Use tools agents already know.** Find a line with `rg`, `grep` and [shell pipelines](https://reme.agentscope.io/en/shell). Use [Python CodeAct](https://reme.agentscope.io/en/python) in a sandbox to aggregate, deduplicate and save results across files. The file tools run without a model.
- **Pick up work in another session.** The optional [Context Layer](https://reme.agentscope.io/en/context_agent) turns authorized Codex and Claude Code conversations into session handoffs, project decisions and long-term preferences. Other agents can query them through the CLI or MCP.

## Quick start

Reproduce the email investigation with the `file_system` preset. It does not collect sessions or require an API key.

**1. Start the file service.** You’ll need Python 3.11+ and a Rust toolchain. Activate a virtual environment at the [repository root](https://github.com/agentscope-ai/ReMe). Leave the service running in the first terminal.

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

**2. Find the evidence.** Activate the same environment in a second terminal. Write two days of notes and search for the message ID. Use an empty demo workspace because `Add File` overwrites existing files with the same names.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/mon.md
+The client timed out sending mail 42.
+TODO trace mail 42
*** Add File: daily/tue.md
+The server accepted mail 42 before the timeout.
+TODO trace mail 42
+TODO test retries with the same message ID
*** End Patch
PATCH

reme shell cmd="rg -n 'mail 42' remefs://daily"
```

The first line of `tue.md` explains why a retry could deliver a duplicate. **The server had already accepted the email when the client timed out.**

**3. Leave a handoff.** The two notes contain three TODO lines. This script merges duplicates and keeps the source paths and line numbers.

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://daily", glob="*.md"):
    tasks.setdefault(hit.text, []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://digest/handoff.md", stdin="\n".join(lines), create_only=True)
PY

reme shell cmd="cat remefs://digest/handoff.md"
```

```text
TODO trace mail 42 (remefs://daily/mon.md#2, remefs://daily/tue.md#2)
TODO test retries with the same message ID (remefs://daily/tue.md#3)
```

Open `.reme-shell-demo/mailer/digest/handoff.md` in your editor to see the same list. The script uses `create_only=True` to protect an existing handoff. Use a fresh workspace to repeat the demo.

## Use ReMe with your agent

Keep the service running. Give any agent that can run `reme` the [ReMe Skill](reme/builtin/skills/reme/SKILL.md). No dedicated plugin is required. Try this prompt in a new session.

> Read `remefs://digest/handoff.md` with ReMe and check the original notes from both days. Should we increase the email retry count? Cite the evidence and suggest the next test.

Terminal agents can run `reme shell`, `reme python` and `reme search` directly. Tool-only clients can connect to `http://127.0.0.1:2333/mcp`.

[Integration guide](https://reme.agentscope.io/en/integration) · [Command reference](https://reme.agentscope.io/en/reference/jobs) · [Built-in skills](https://reme.agentscope.io/en/reference/skills)

## Share context across sessions

To have ReMe maintain handoffs automatically, use the `default` preset. It extends `file_system` with session connectors and Context Agents.

**Choose which logs the model may read before starting the service.** Running `reme start` without an explicit preset watches `~/.codex/sessions` and `~/.claude/projects` by default and sends selected content to the configured model. Follow the [configuration guide](https://reme.agentscope.io/en/configuration) to set your model, `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS`. Stop the first service and start a separate workspace.

```bash
python -m pip install ./rust -e ".[core]"
reme start config=default workspace_dir=.reme-shell-demo/context
```

Connectors start at the end of each log by default. Have a new conversation in an authorized directory after startup. Connectors queue new messages in inboxes. Context Agents read the source material and update the relevant `OVERVIEW.md` files. Once processing finishes, query each scope from the second terminal. Project results require a directory mapping.

```bash
reme list_context type=session
reme list_context type=project
reme list_context type=global
```

The new workspace starts empty. Here’s how files from both workflows can coexist in a workspace with a project called `mailer`.

```text
remefs://
├── daily/mon.md                       # Original notes
├── digest/handoff.md                  # A handoff written by your agent
├── auto_memory/codex/<id>/OVERVIEW.md # Findings from one session
├── project/mailer/OVERVIEW.md         # Project decisions and open questions
└── dream_global/OVERVIEW.md           # Preferences shared across projects
```

[Map project directories](https://reme.agentscope.io/en/context) to share one project record across multiple checkouts. A personal agent can check [pending reminders](https://reme.agentscope.io/en/reminder) with `reme manage_reminder action=list status=pending` and deliver them through its own notification channels.

<details>
<summary>Change storage backends and keep the same remefs:// paths</summary>

ReMe stores files locally by default. You can also use SQLite, SSH or SFTP. Switching backends does not migrate existing files. To try SQLite, stop the current service, start an empty workspace and repeat steps 2 and 3 of the quick start.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

[Files and permissions](https://reme.agentscope.io/en/file_system) · [Docker and backups](https://reme.agentscope.io/en/deployment) · [Custom storage](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)

</details>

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
