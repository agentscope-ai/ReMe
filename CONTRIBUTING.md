# Contributing to ReMe

English · [简体中文](CONTRIBUTING_ZH.md)

A useful contribution starts with an example someone else can reproduce. A failing test, a corrected command or two synthetic log entries can be enough.

| I want to… | Start here |
| --- | --- |
| Report a problem or suggest a feature | [Search existing issues](https://github.com/agentscope-ai/ReMe/issues), then [open a report](https://github.com/agentscope-ai/ReMe/issues/new/choose). Include the command, minimal config, expected result, actual result and environment. For a feature, show how someone would use it. |
| Improve a guide | Try the [quick start](docs/en/quick_start.md) in a fresh workspace. Fix the first step you cannot reproduce and show the expected output. |
| Track changes in a domain | Build a [Context Agent](docs/en/plugins/domain_context_agent.md) that decides when new evidence warrants a note or reminder. |
| Import sessions from another coding assistant | Implement a [Harness Connector](docs/en/plugins/harness_connector.md) and replay a short synthetic log. |
| Give an existing agent access to notes | Follow the [Skill and CLI guide](docs/en/integration.md). This integration needs no plugin. |

If you know what to build, start with [a shared command](docs/en/plugins/job_step.md) or [a storage backend](docs/en/plugins/storage_backend.md). If you are choosing an approach, see the [developer overview](docs/en/developers.md#extensions).

## Set up a checkout

Fork [ReMe](https://github.com/agentscope-ai/ReMe), clone your fork and create a branch from the latest `main`. Run the commands below from the repository root. For a documentation-only change you can go straight to [the site checks](#documentation).

Use Python 3.11 or later. The examples use Bash or Zsh. In PowerShell activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core,dev]"
python -m pip check
```

This installs the published `reme-engine` pinned in [pyproject.toml](pyproject.toml). Python development needs no local Rust build. For changes to the engine itself, follow the [Rust guide](rust/README.md) and [engine checks](.github/workflows/_build-engine.yml).

### Try a change without a model

Start a file service in the first terminal. Use a fresh workspace. The `file_system` preset leaves personal session collection off. A plain `reme start` selects `default` and can read local Codex and Claude logs.

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/contributing
```

In a second terminal, activate the same environment and run these commands.

```bash
reme health_check
reme shell cmd="mkdir -p remefs://project/demo"
reme shell cmd="echo hello > remefs://project/demo/note.md"
reme shell cmd="cat remefs://project/demo/note.md"
```

Expect a healthy service and `hello` from the final command. Stop the service with Ctrl+C in the first terminal. To run just one local job without starting a server, use `reme start config=file_system job=version workspace_dir=.reme-shell-demo/contributing`.

## Find the code and the closest test

Trace one user action through the [architecture](docs/en/architecture.md). For the `cat` example, the [file system preset](reme/builtin/config/file_system.yaml) maps `shell` to `fs_shell_step`. [ShellStep](reme/steps/file_system/execution.py) resolves access to the workspace before the [FileSystem](reme/components/file_system/service.py) uses its storage backend. Check the [default preset](reme/builtin/config/default.yaml) too, since it overrides the Shell step.

Implementation guides cover [jobs and permissions](docs/en/runtime.md), [virtual shell pipelines](docs/en/shell_engine.md), [indexes](docs/en/memory_search.md#indexes) and [storage backends](docs/en/plugins/storage_backend.md).

| Change | Where to look | What to test |
| --- | --- | --- |
| CLI, HTTP, MCP or Jobs | `reme/services/`, `reme/jobs/` and `reme/core/` | Compare HTTP and MCP access in [test_file_system.py](tests/unit/test_file_system.py). Check error reporting and final events in [test_stream_response.py](tests/unit/test_stream_response.py). |
| Storage and file operations | [Storage contract](reme/components/storage/base.py) and `reme/steps/file_system/` | Try a stale write and an unauthorized path. Check that the original file survives. |
| Shell and Python | [Shell](docs/en/shell.md) and [Python](docs/en/python.md) | Check early pipeline termination on Local and SQLite in [test_shell_batching.py](tests/unit/test_shell_batching.py). Verify nested Python calls retain the caller’s limits. |
| [Memory search](docs/en/memory_search.md) | `reme/components/index/` | Reproduce a missed match with two notes. Verify text and line numbers after restarting and rebuilding. Workspace files remain the source of truth. |
| Benchmarks | [Shell cases](benchmark/performance/shell/cases.py) and [published measurements](benchmark/performance/README.md) | Compare output, exit status and changed files across Bash, Local and SQLite before reporting timings. Include environment, repetitions, median and P95. |

Run a focused test first. For example, this checks a write over HTTP followed by a read through MCP.

```bash
python -m pytest tests/unit/test_file_system.py::test_http_and_mcp_share_workspace -q
```

## How do I reproduce a bug in a test?

Suppose a user sees the same reply twice after a restart. Replace their chat with one synthetic question and one reply, each with a stable ID. See the [watcher tests](tests/unit/test_harness_watchers.py) and [inbox tests](tests/unit/test_harness_inbox.py).

1. Create a workspace with `tmp_path`. Collect messages `m1` and `m2` and check each ID appears once.
2. Restart against the same workspace and reread the log. Check IDs and order as well as command success.
3. Append a new question and reply. Verify they arrive so that a watcher which simply stops collecting cannot pass.

Verify the test reproduces the issue before changing the code. After fixing it, rerun the case and then the group. The [harness example](docs/en/plugins/harness_connector.md#resume) provides runnable sample logs.

## Contribute a plugin

Follow the [plugin guide](docs/en/plugins/index.md) for registration and configuration. Use isolated workspaces and mock external providers. Only install and validate trusted code.

When changing an entry point, manifest or task template, [test a wheel](docs/en/plugins/testing.md) outside the repository. Verify the YAML files visible in development also ship in the package.

### Domain Context Agent

Start with an existing note and one new event. For example, a team relies on a paper that the authors later revise. The connector collects evidence. The task defines what to remember and when to notify the user.

| Input | Expected result |
| --- | --- |
| No new version | Preserve the note and stay silent. |
| A correction clarifies an experiment | Update the note with the source and version. |
| A revision overturns a conclusion the team relies on | Update the conclusion and send one reminder with evidence. |
| Processing stops after sending, before acknowledgement | Replay the same input and verify that only one reminder exists. |

The [Auto Finance manifest](plugins/auto-finance/src/reme_auto_finance/plugin.yaml) pairs an agent with a same-name inbox. The default `manage_agent` job discovers loaded agents automatically. Follow its [tests](plugins/auto-finance/tests/test_auto_finance.py) to check pending messages and retries.

```bash
python -m pip install -e ./plugins/auto-finance
reme plugins validate auto-finance
python -m pytest plugins/auto-finance/tests -q --tb=short
```

### Harness Connector

Compare the [Codex](reme/components/connector/harness/codex.py) and [Claude Code](reme/components/connector/harness/claude_code.py) parsers. Replay two synthetic turns with `start_at: beginning`, append a third, restart and poll again. Each turn should appear once. Simulate a failed write, then check recovery, redaction, authorized reads, [context queries](docs/en/context.md) and cleanup. Connector `agent_names` selects the inboxes that receive sessions.

```bash
python -m pytest tests/unit/test_harness_watchers.py tests/unit/test_harness_inbox.py -q
```

## Documentation

Edit the source that owns the page. The site regenerates `github-pages/.generated/` and `github-pages/dist/` on each build.

| Page | Source |
| --- | --- |
| Guides and tutorials | Matching files under `docs/en/` and `docs/zh/` |
| Overview and contributing | `README.md`, `README_ZH.md`, `CONTRIBUTING.md` and `CONTRIBUTING_ZH.md` |
| Auto Finance | `plugins/auto-finance/README.md` (Chinese) and `docs/en/plugins/auto-finance.md` (English) |
| Job and Skill references | `reme/builtin/config/` and `reme/builtin/skills/` |

Use Node.js 22.13 or later. Run the [site checks](github-pages/README.md) in order. The tests and build share generated files.

```bash
cd github-pages
npm ci
npm test
npm run build
```

Open both translations from the sidebar. Follow an inline link and check the title, selected tab and destination section. Run example commands in a fresh workspace and compare the output. Return to the repository root with `cd ..`.

## Open a pull request

From the repository root, run the checks relevant to your change. For Python changes run the full suite below. Plain `pytest` defaults to `tests/unit`. Plugin suites run separately. For a built Docker image, use `python tests/docker/smoke_image.py --image reme:smoke` with your image tag.

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short
pre-commit run --all-files
git diff --check
```

Push your branch to your fork and open a pull request against `agentscope-ai/ReMe` on `main`. Follow the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

- **What changed?** Show a minimal before-and-after example and link any related issue. Update affected presets, Skills and examples with the code.
- **Validation.** Include your commands, results and skipped checks. For a fix, include a regression test that fails on the original behavior.
- **User impact.** Describe changes to commands, configuration, permissions or workspace files, including anything users need to do.

Review the staged diff with `git diff --cached`. Keep secrets, personal paths, real sessions, private notes and generated output out of commits, logs and screenshots.
