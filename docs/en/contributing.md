# Contributing to ReMe

We especially welcome two kinds of plugins. If you know a domain well, build a **Context Agent** that decides how new evidence changes existing notes. If you know the log format of a coding assistant, build a **Harness Connector** that brings its sessions into ReMe.

To give an existing agent access to ReMe notes, follow the [Skill and CLI integration guide](./integration.md).

## Build a domain Context Agent

Pick a question worth tracking over time. Suppose a research team cites a paper and the authors publish a revision. Which notes need updating? When should the team hear about it?

| Synthetic input | Expected behavior |
| --- | --- |
| No new version | Leave the note unchanged and send no reminder |
| A revision clarifies an experimental parameter | Update the note with the source and version without sending a reminder |
| A correction overturns a finding the project relies on | Update the conclusion and send the designated recipient one reminder with supporting evidence |
| Processing stops after sending the reminder but before acknowledging the message | Reuse the event key on retry so the recipient gets no duplicate reminder |

The same exercise works for email, project updates or business events. Start with one incoming message, the existing note and the outcome you expect. Then choose the tools the agent needs.

1. Explore [Auto Finance](./plugins/auto-finance.md) in `plugins/auto-finance/`. Its connector collects evidence. The domain task defines what to record and when to notify.
2. Follow the [domain Context Agent guide](./plugins/domain_context_agent.md) to specify sources, freshness, read and write permissions, and reminder conditions. Reuse ReMe’s inboxes, scheduling and reminders.
3. Cover the four cases above with synthetic inputs in the plugin’s tests. Check the notes, inbox acknowledgements and reminder count. See `plugins/auto-finance/tests/test_auto_finance.py` for examples.

## Add a Harness Connector

A harness is a tool that stores agent sessions, such as Codex or Claude Code. To add another log format, start with a synthetic log containing two turns.

1. Follow the [Harness Connector example](./plugins/harness_connector.md) to identify the session, turns, working directory and final responses. Compare the Codex and Claude Code implementations in `reme/components/connector/harness/`.
2. In an isolated workspace, set `start_at: beginning` to read the entire sample. Append a third turn, restart and poll again. Verify that all three turns appear exactly once. Simulate a failed write and check that unacknowledged messages remain available for retry.
3. Check that sensitive fields are redacted and unauthorized paths remain inaccessible. For a complete integration, also test [context queries](./context.md) and resource cleanup.

Start with the restart and unacknowledged-message tests in `tests/unit/test_context_layer.py`. The [plugin guide](./plugins/index.md) covers registration, installation and activation for both plugin types.

## Start with a small change

| Area | A first contribution | How to verify it |
| --- | --- | --- |
| Documentation and examples | Follow the [quick start](./quick_start.md) in an empty workspace and fill in a missing step | Run both language versions from scratch and check the output |
| [File system and storage](./file_system.md) | Use `reme/components/storage/base.py` to write a concurrent edit test | Check that a stale version cannot overwrite newer content and that paths stay within the workspace |
| [Shell](./shell.md) | Add a pipeline that stops early to `tests/unit/test_shell_batching.py` | Check output and exit status, then confirm that reading stops once the command has enough input |
| [Memory search](./memory_search.md) | Reproduce a missed or incorrect match with two synthetic notes | Verify source text and line numbers, rebuild the index and repeat the query |
| Benchmarks | Add a realistic task with expected output to `benchmark/performance/shell/cases.py` | Compare Bash, Local and SQLite results before reporting the environment, trial count, median and P95 |

You can also [report a bug or suggest a feature](https://github.com/agentscope-ai/ReMe/issues). Search existing discussions first. Include the smallest configuration and commands that reproduce the problem, plus the expected and actual results. For a feature request, show how someone would use it.

## Verify your change locally

Use an isolated Python 3.11+ environment at the repository root. Run the tests closest to your change first. For example, to work on session collection, run the following commands.

```bash
python -m pip install -e ".[core,dev]"
python -m pytest tests/unit/test_context_layer.py -q
```

For plugin changes, install the plugin so ReMe can discover it by name. Validation imports plugin code, so only validate plugins you trust. Here’s how to check Auto Finance.

```bash
python -m pip install -e ./plugins/auto-finance
reme plugins validate ./plugins/auto-finance
python -m pytest plugins/auto-finance/tests -q
```

Run the following checks before submitting code. Mock external providers and use temporary workspaces.

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short
pre-commit run --all-files
```

Keep guides in `docs/en/` and `docs/zh/` in sync. The site builds its overview pages from `README.md` and `README_ZH.md` at the repository root. Use Node.js 22.13+ to check and build the site.

```bash
cd github-pages
npm ci
npm test
npm run build
```

## Submit a pull request

- **What changes for users?** Include a minimal example and expected result. Link any related issue. For CLI or Job changes, update the configuration, Skill and examples together.
- **How did you verify it?** List commands, results and any checks you skipped. For a bug fix, include a test that reproduces the original failure.
- **What happens to existing workspaces?** Explain changes to commands, configuration, file formats or permissions and any action users need to take. Workspace files are the source of truth. Indexes and caches must remain rebuildable.

Check code, fixtures and logs for credentials, tokens, personal paths, real conversations and private memory before submitting.
