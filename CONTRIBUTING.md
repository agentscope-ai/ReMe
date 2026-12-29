# Contributing to ReMe

English · [简体中文](CONTRIBUTING_ZH.md)

Start with an example someone else can reproduce. For a docs-only change, go to [Documentation](#documentation).

| I want to… | Start here |
| --- | --- |
| Report a problem or suggest a feature | [Search existing issues](https://github.com/agentscope-ai/ReMe/issues), then [open a report](https://github.com/agentscope-ai/ReMe/issues/new/choose). Include the command, minimal config, expected result, actual result and environment. For a feature, show how someone would use it. |
| Improve a guide | Try the [quick start](docs/en/quick_start.md) in a fresh workspace. Fix the first step you cannot reproduce and show the expected output. |

Use the [developer guide](docs/en/developers.md#extensions) to choose a connector, domain agent, storage backend or command. To give an existing agent access to notes, [use a Skill and the CLI](docs/en/integration.md).

## Set up a checkout

Fork [ReMe](https://github.com/agentscope-ai/ReMe), clone your fork and branch from the latest `main`. From the repository root, use Python 3.11+ with Bash or Zsh.

```bash
pip install -e ".[core,dev]"
pip check
```

The root project builds `reme-ai`. The [framework](app/README.md) has its own version and [release workflow](.github/workflows/release-app.yml). Run it manually to check the package. Push a matching `app-vX.Y.Z` tag to publish it.

ReMe, CI and Docker install the published `reme-app` version allowed by [pyproject.toml](pyproject.toml). Release framework changes before requiring them in ReMe. For framework work, use a separate environment and follow the [framework development guide](app/README.md#development).

This installs the published `reme-engine` pinned in [pyproject.toml](pyproject.toml). Python development needs no local Rust build. For changes to the engine itself, follow the [Rust guide](engine/README.md) and [engine checks](.github/workflows/_build-engine.yml).

### Try a change without a model

Start a file service in the first terminal. Use a fresh workspace. The `file-system` plugin leaves personal session collection off. A plain `reme start` selects `default` and can read local Codex and Claude logs.

```bash
reme start 'plugins=["file-system"]' workspace.root=.reme-shell-demo/contributing
```

Open terminal two in the same checkout.

```bash
reme health_check
reme shell cmd="mkdir -p remefs://project/demo"
reme shell cmd="set -C && echo hello > remefs://project/demo/note.md"
reme shell cmd="cat remefs://project/demo/note.md"
```

Expect `ready=true` and `hello`. Stop the service with Ctrl+C in terminal one.

## Find the code and the closest test

Trace the `cat` command above. The [file system manifest](reme/plugins/file_system/plugin.yaml) maps `shell` to `fs_shell_step`. [ShellStep](reme/plugins/file_system/steps/execution.py) resolves access and [FileSystem](reme/plugins/file_system/components/file_system/service.py) reads the note through its storage backend. The [default preset](reme/builtin/config/default.yaml) inherits this command.

| Change | Where to look | What to test |
| --- | --- | --- |
| Shared CLI, HTTP, WebSocket, MCP or Job execution | [Application framework](app/src/) | Test with an empty plugin list in [the framework suite](app/tests/unit/). Keep the framework, version and tests self-contained in `app/`. |
| ReMe presets, file transfers or rendering | [ReMe](reme/core/application/host.py) and [protocol adapters](reme/core/services/) | Compare HTTP and MCP access in [test_file_system.py](tests/unit/test_file_system.py). Check error reporting and final events in [test_agent_events.py](app/tests/unit/test_agent_events.py). |
| Storage and file operations | [Storage contract](reme/plugins/file_system/components/storage/base.py) and `reme/plugins/file_system/steps/` | Try a stale write and an unauthorized path. Check that the original file survives. |
| Shell and Python | [Shell](docs/en/shell.md) and [Python](docs/en/python.md) | Check early pipeline termination on Local and SQLite in [test_shell_batching.py](tests/unit/test_shell_batching.py). Verify nested Python calls retain the caller’s limits. Compare output, status and files in [Linux command tests](tests/unit/test_shell_linux.py). |
| [Memory search](docs/en/memory_search.md) | `reme/plugins/file_system/components/index/` | Reproduce a missed match with two notes. Verify text and line numbers after restarting and rebuilding. Workspace files remain the source of truth. |
| Benchmarks | [Shell cases](benchmark/performance/shell/cases.py) and [published measurements](benchmark/performance/README.md) | Compare output, exit status and changed files across Bash, Local and SQLite before reporting timings. Include environment, repetitions, median and P95. |

Start with a focused test. This one writes a file over HTTP and reads it back through MCP.

```bash
python -m pytest tests/unit/test_file_system.py::test_http_and_mcp_share_workspace -q
```

## How do I reproduce a bug in a test?

Suppose a user sees the same reply twice after a restart. Replace their chat with one synthetic question and one reply, each with a stable ID. See the [watcher tests](tests/unit/test_harness_watchers.py) and [inbox tests](tests/unit/test_harness_inbox.py).

1. Create a workspace with `tmp_path`. Collect messages `m1` and `m2` and check each ID appears once.
2. Restart against the same workspace and reread the log. Check IDs and order as well as command success.
3. Append a new question and reply. Verify they arrive so that a watcher which simply stops collecting cannot pass.

Verify the test reproduces the issue before changing the code. After fixing it, rerun the case and then the group. The [harness example](docs/en/plugins/harness_connector.md#resume) provides runnable sample logs.

## Keep tests fast

- Exercise input combinations where the behavior lives. For example, test malformed JSON in the decoder and keep representative recovery cases for each watcher. Repeat a scenario across storage backends only when storage affects the result.
- When only persisted state changes, close the app and use `async with restart(app) as app` from [native_cases.py](tests/unit/native_cases.py). This creates fresh components from the same plan. Use a fresh configuration for changes to settings, environment or plugin discovery. Keep process restart tests in separate processes and isolate each test’s workspace.
- Run the affected group before and after with `--durations=20`. Compare the group total as well as individual cases. Explain significant increases in the PR and avoid timing assertions that depend on runner speed. Keep [wheel checks](.github/workflows/ci-python.yml) focused on installed resources and public entry points.

## Contribute a plugin

Follow the [plugin guide](docs/en/plugins/index.md) to register and configure a trusted plugin. Use an isolated workspace and mock external providers. After changing an entry point, manifest or task template, [test the wheel](docs/en/plugins/testing.md) outside the repository and check that the YAML files ship with it.

### Domain Context Agent

Start with an existing note and one new event. For example, a team relies on a paper that the authors later revise. The connector collects evidence. The task defines what to remember and when to notify the user.

| Input | Expected result |
| --- | --- |
| No new version | Preserve the note and stay silent. |
| A correction clarifies an experiment | Update the note with the source and version. |
| A revision overturns a conclusion the team relies on | Update the conclusion and send one reminder with evidence. |
| Processing stops after sending, before acknowledgement | Replay the same input and verify that only one reminder exists. |

The [Auto Finance manifest](plugins/auto-finance/src/reme_auto_finance/plugin.yaml) routes messages to the agent named in `refs.recipient`. The agent owns its inbox and configures batching under `settings.inbox`. Extend the `default` preset to include the shared `manage_agent` Job. It lists the loaded background agents. Follow its [tests](plugins/auto-finance/tests/test_auto_finance.py) to check pending messages and retries.

Follow the [installation](docs/en/plugins/index.md#install) and [offline tests](docs/en/plugins/testing.md#tests) before running a live collector.

### Harness Connector

Compare the [Codex](reme/plugins/context/components/connector/harness/codex.py) and [Claude Code](reme/plugins/context/components/connector/harness/claude_code.py) parsers. Reuse the restart case above, simulate a failed write and check recovery, redaction and permissions. Verify delivery to each agent selected by `refs.recipients`.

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
| Shell benchmarks | `benchmark/performance/README.md` and `benchmark/performance/README_ZH.md` |
| Agents and tools | The [Python exporter](github-pages/scripts/reference.py) loads the packaged templates and tool schemas. The [site renderer](github-pages/scripts/agent-reference.mjs) formats the exported text. |
| Job and Skill references | `app/src/builtin/`, `reme/plugins/`, `reme/builtin/config/` and `reme/builtin/skills/` |

Follow the [local site guide](github-pages/README.md#validate-and-publish) for installation, checks and preview. Run example commands in a fresh workspace and compare the output.

## Open a pull request

From the repository root, run the checks relevant to your change. For Python changes run the full suite below. Plain `pytest` defaults to `tests/unit`. Plugin suites run separately. For a built Docker image, use `python tests/docker/smoke_image.py --image reme:smoke` with your image tag.

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short --durations=20
pre-commit run --all-files
git diff --check
```

For Shell changes, keep the [offline tests](tests/unit/test_shell_linux.py) fast on every platform. The
[GNU/Linux workflow](.github/workflows/ci-shell.yml) runs the [live comparison](tests/linux/test_shell.py)
separately on Ubuntu 24.04 with Python 3.11. Install the reference tools listed in the workflow and run
`python -m pytest tests/linux -q --tb=short`. Add one Bash script per line to [cases.txt](tests/linux/cases.txt).
`@` stands for the test project. Each script runs in fresh Bash, Local and SQLite workspaces. Compare the
exit code, stdout, presence of stderr and resulting file tree. Keep known differences in `DIFFERENCES`
with explicit expectations for both sides. Move a script back to the direct comparison when it matches.

Push your branch to your fork and open a pull request against `agentscope-ai/ReMe` on `main`. Follow the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

- **What changed?** Show a minimal before-and-after example and link any related issue. Update affected presets, Skills and examples with the code.
- **Validation.** Include your commands, results and skipped checks. For a fix, include a regression test that fails on the original behavior.
- **User impact.** Describe changes to commands, configuration, permissions or workspace files, including anything users need to do.

Review the staged diff with `git diff --cached`. Keep secrets, personal paths, real sessions, private notes and generated output out of commits, logs and screenshots.
