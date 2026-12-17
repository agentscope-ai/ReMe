<h1 align="center">
  <img src="docs/figure/reme_logo.png" width="50%" alt="ReMe">
</h1>

<p align="center">
  <strong>A local-first file system for AI agent memory</strong><br>
  <code>&gt;_</code> Run shell commands or <code>&lt;/&gt;</code> write Python code. Both work on the same files.
</p>

<p align="center">
  <a href="./README_ZH.md">简体中文</a> · <a href="#try-it-locally">Try it</a> · <a href="https://reme.agentscope.io/en/">Documentation</a> · <a href="https://pypi.org/project/reme-ai/">PyPI</a> · <a href="#research">Research</a>
</p>

An agent can use familiar Linux commands to find tasks in meeting notes, then write a short Python program to remove duplicates and save a handoff.
Your application chooses local files or a database. The agent uses the same `remefs://` paths, commands, and code with either backend.

<img src="docs/figure/reme-filesystem-flow.svg" width="100%" alt="An AI agent uses reme_shell or reme_python to access the same ReMe file system backed by local files or a database.">

## Why a file system?

- **Linux-style shell.** Pipe `rg` into `head` to return just the first few matching lines. ReMe’s native Rust engine
  processes streams of authorized data. Each `reme shell` call starts fresh and runs a supported subset of Linux commands and flags.
- **Python CodeAct.** An agent can express a multi-step action as code. In one `reme python` call it can read notes,
  remove duplicates, save a report, and return just a count. The code runs in a WASI sandbox and accesses files through the preloaded `reme` object.
- **Memory as File.** A decision, preference, or procedure has a path that another agent can read and update.
  With the default local backend, you can open the same Markdown in your editor and track changes in Git.
- **File as Memory.** Bring existing Markdown into `daily/` or `digest/`. ReMe builds [BM25 search](https://reme.agentscope.io/en/memory_search),
  a [tag index](https://reme.agentscope.io/en/blog_20260920), and a link graph from the notes. All three can be rebuilt from the files.

## Try it locally

**Two meetings, three mentions, two distinct tasks.** Find the original lines and save a handoff for the next agent.
This example runs without an LLM or API key.

From the [repository root](https://github.com/agentscope-ai/ReMe), use a fresh Python environment and a Rust toolchain.
Build the engine and leave the service running in the first terminal.

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/local
```

This example uses `file_system`. With `reme-ai[core]` installed, `reme start` watches Codex and Claude Code sessions and sends selected conversations to the configured model. Review the [log directories and model settings](https://reme.agentscope.io/en/configuration) first.

In a second terminal with the same environment, use `reme apply_patch` to write both notes and `reme shell` to search them. Start with an empty demo workspace because `Add File` overwrites files with the same names.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/mon.md
+TODO publish docs
*** Add File: daily/tue.md
+TODO publish docs
+TODO run tests
*** End Patch
PATCH

reme shell <<'SH'
notes=remefs://daily
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
SH
```

The quoted `SH` passes the script unchanged to ReMe. The `for` loop visits each Markdown note. `grep -n` finds tasks with line numbers, `head` keeps up to five per note, and `if` skips notes with no tasks. Both meetings mentioned publishing the docs.

```text
remefs://daily/mon.md
1:TODO publish docs
remefs://daily/tue.md
1:TODO publish docs
2:TODO run tests
```

Use `reme python` to remove duplicates and save the handoff. The script searches the files again so the per-note preview cannot limit the count.
It checks for truncated results before saving. `create_only=True` protects an existing handoff.

```bash
reme python <<'PY'
hits = reme.grep("^TODO ", "remefs://daily", glob="*.md")
if hits.truncated:
    raise ValueError("Narrow the search before counting")
tasks = sorted({hit.text.strip() for hit in hits.matches})
reme.tee("remefs://digest/handoff.md", stdin="\n".join(tasks), create_only=True)
print(len(tasks))
PY
```

The script prints `2`. The next agent can read the handoff without seeing either meeting transcript.

```bash
reme shell cmd="cat remefs://digest/handoff.md"
```

The file contains `TODO publish docs` and `TODO run tests`, one per line.
You can also open `.reme-shell-demo/local/digest/handoff.md` directly.

If you already have a local script or patch, [read it from standard input](https://reme.agentscope.io/en/reference/cli#stdin) with `reme python < script.py` or `reme apply_patch < changes.patch`.

## Change storage, keep the commands

Each ReMe file system uses one storage backend. Both tools respect the paths you grant them.
With `file_system`, the shell and Python can read `resource/` and read or write `daily/`, `digest/`, and `project/`.
The shell cannot launch arbitrary host programs. Sandboxed Python has no direct host file or network access.

| Storage | What the application does |
| --- | --- |
| Local files | Maps `remefs://digest/handoff.md` to a file under the workspace directory. |
| Database | Maps the same path to stored file content. ReMe includes a SQLite backend. To connect another database, implement and register a [storage adapter](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py). |

To try database storage, stop the first service with Ctrl+C. Start a fresh workspace using the built-in SQLite adapter.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

Repeat the second terminal's commands unchanged. The handoff now lives in the database. Switching storage does not copy existing data.
For a custom backend, available operations depend on the adapter and its permissions.

## Connect your agent

Give Codex, Claude Code, or another agent access to the [ReMe CLI](https://reme.agentscope.io/en/reference/cli) in an authorized terminal. Keep the service running and check that the agent can run `reme`. The [ReMe skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme/SKILL.md) explains how to use the commands in this workspace.

```bash
reme health_check
reme help
reme shell cmd="rg -n 'TODO publish docs' remefs://daily"
```

Try this request.

> Use the ReMe CLI to read `remefs://digest/handoff.md`. Which task came up in both meetings? Check the original notes and cite both lines with their file names and line numbers.

The CLI connects over HTTP by default. For clients that only support tool calls, use [MCP](https://reme.agentscope.io/en/services#mcp).

[CLI reference](https://reme.agentscope.io/en/reference/cli) · [Jobs](https://reme.agentscope.io/en/reference/jobs) · [`reme/builtin/config/default.yaml`](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml)

## Research

| Paper | Research question |
| --- | --- |
| [ReMe · Findings of ACL](https://aclanthology.org/2026.findings-acl.829/) | How can an agent turn past experience into procedures it can reuse and refine? |
| [ExpG](https://arxiv.org/abs/2608.03403) | Which lessons from earlier tool calls help an agent choose its next action? [Experiments](https://reme.agentscope.io/en/benchmarks/toolmemory) |
| [HoMe](https://arxiv.org/abs/2611.34624) | How can evaluation failures guide improvements to a memory system? [Method and results](https://reme.agentscope.io/en/blog_20261124) |

Explore the evaluation reports for [LongMemEval](https://reme.agentscope.io/en/benchmarks/longmemeval), [BEAM](https://reme.agentscope.io/en/benchmarks/beam), [MemLens](https://reme.agentscope.io/en/benchmarks/memlens), [MobileMem](https://reme.agentscope.io/en/benchmarks/mobilemem), and [π-Bench](https://reme.agentscope.io/en/benchmarks/pibench).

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

[Contributing](https://reme.agentscope.io/en/contributing) · [Issues](https://github.com/agentscope-ai/ReMe/issues) · <a href="./LICENSE">Apache 2.0</a>
