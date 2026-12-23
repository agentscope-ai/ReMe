# Run your first plugin

Use the repository’s [Auto Finance](./auto-finance.md) plugin. It normally reviews news and calendar updates to decide what to remember. First run it with test data, then start a service and check whether the plugin loaded.

**You won’t need model credentials or personal chat logs.** Installation downloads dependencies. Tests use simulated data, and the demo service disables session capture and scheduled finance collection.

<a id="run-an-example"></a>

If you just want an existing agent to search notes, see [Connect your agent](../quick_start_agent.md). Here you will install a separate Python package that adds a new agent to ReMe.

## 1. Install ReMe and the plugin together {#install}

Open two terminals at the [ReMe repository](https://github.com/agentscope-ai/ReMe) root. Check for `pyproject.toml` and `plugins/auto-finance/`. These examples use Bash or Zsh and Python 3.11 or later.

Create a virtual environment in terminal one. If you already have a development environment for this checkout, activate it and run the last command. Installation and validation execute package code, so use trusted sources.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core,dev]"
reme plugins install --editable ./plugins/auto-finance
```

The first install command sets up ReMe and its development tools. The second installs the plugin and dependencies including `finance-mcp`. With `--editable`, Python uses the source directory. Restart after editing Python code. Reinstall after changing package entry points.

<a id="from-package-to-running-agent"></a>

## 2. Check discovery in this environment {#verify}

Stay in terminal one. The `reme plugins` commands run locally without a ReMe server.

```bash
reme plugins list
reme plugins show auto-finance
reme plugins validate auto-finance
```

| Command | Look for | What it tells you |
| --- | --- | --- |
| `list` | `auto-finance` under `PLUGIN` | This environment discovered the entry point |
| `show` | `Entry point` is `reme_auto_finance` and `Default jobs` includes `run_auto_finance` | The package and its declared tasks are discoverable |
| `validate` | `Valid ReMe plugin: auto-finance` | The declared classes import and pass validation with the default preset |

The distribution is `reme-auto-finance` and the Python import is `reme_auto_finance`. **Use `auto-finance` to select the plugin in ReMe commands and configuration.** The mapping lives in [pyproject.toml](../../../plugins/auto-finance/pyproject.toml).

## 3. Exercise the plugin with test data {#test}

Validation does not fetch news or process messages. Run the bundled tests to exercise the actual workflow.

```bash
python -m pytest plugins/auto-finance/tests -q
```

Continue when the tests pass without failures. Search the [test file](../../../plugins/auto-finance/tests/test_auto_finance.py) for these examples.

- `test_one_failed_feed_does_not_block_the_other` checks whether a healthy feed still delivers messages when another fails.
- `test_same_source_revision_is_new_but_same_version_is_consumed_once` checks that a repeated version is handled once and a revision is processed again.

<a id="declare-and-override-settings"></a>

## 4. Load the plugin in a service {#start}

Create `finance-demo.yaml` at the checkout root. This exercise selects the plugin while disabling both chat watchers and the scheduled finance Job.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance: {enabled: false}
```

In terminal one, look for `yes` under `ENABLED` on the `auto-finance` row, then start the server. Use a fresh workspace to avoid processing queued data from another run. If the default port is busy, [choose another port](../troubleshooting.md#connection).

```bash
reme plugins list --config finance-demo.yaml
reme start config=finance-demo.yaml workspace_dir=.reme-shell-demo/finance
```

Leave the service running. In terminal two, activate the same environment and check the server and agent.

```bash
source .venv/bin/activate
reme health_check
reme manage_agent action=list agent_name=auto-finance
reme manage_agent action=get_task agent_name=auto-finance
```

The health check should return `healthy`. A fresh workspace normally reports the following agent state. The final command displays the instructions, including when the agent should send a reminder.

```json
[
  {
    "agent_name": "auto-finance",
    "enabled": true,
    "running": false,
    "has_pending": false
  }
]
```

**Why is the agent enabled but idle?** `enabled` means it can accept work. `running` reports current execution. We switched off the Job that supplies work, so idle is the expected result.

The `ENABLED=yes` in `reme plugins list --config finance-demo.yaml` only means the configuration selects the plugin. The agent's own switch and the job schedule are independent.

## 5. Stop after the exercise {#stop}

For this exercise, press Ctrl+C in terminal one and wait for shutdown. Reuse the same configuration and workspace next time.

| Goal | Action |
| --- | --- |
| Pause only this agent | Run `reme manage_agent action=disable agent_name=auto-finance` on the live service. This cancels an active run. Use `action=enable` to resume. It leaves the disabled Job unchanged. |
| Start without the plugin | Remove its name from the plugin selection and startup arguments. Remove its `jobs.run_auto_finance` override too, then restart. |
| Uninstall locally | Deselect it first, then run `reme plugins uninstall auto-finance`. Review the prompt for the distribution that provides the entry point. |

Uninstalling leaves workspace memory in place. See [Backup and recovery](../backup.md) before moving or cleaning up data.

## Troubleshooting {#troubleshooting}

**Why does it say `not installed` after installation?** Check paths in the failing terminal. With the environment above, both commands should resolve under the same `.venv/bin`.

```bash
command -v python
command -v reme
python -m pip show reme-auto-finance
```

**Why does validation by directory work but validation by name fail?** `reme plugins validate ./plugins/auto-finance` can read a source tree without installing it. Name-based validation needs the installed entry point in this environment. See [validation code](../../../reme/plugin/validation.py).

**Why does the file show `yes` but the server has no agent?** `list --config` reads the named file. Check the server’s configuration and port, and restart after edits. For a missing `manage_agent` command, check [permissions](../runtime.md). A storage-only plugin has no agent to list.

Continue to [Plugin manifest and configuration](./manifest.md) to see how the switches work. Before connecting live feeds and a model, review [Auto Finance](./auto-finance.md) and the permitted session directories.
