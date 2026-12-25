# Run your first plugin

Follow the bundled [Auto Finance plugin](./auto-finance.md) from installation to loading. Tests use fixtures and the demo disables chat capture and scheduled collection. Installing dependencies requires network access. The exercise needs no model key.

<a id="run-an-example"></a>

To give an existing assistant access to notes, see [Connect your agent](../quick_start_agent.md).

## 1. Install the plugin {#install}

[Prepare the ReMe environment](../developers.md#next) and open two terminals at the repository root. Install the plugin in terminal one.

```bash
reme plugins install --editable ./plugins/auto-finance
```

This installs dependencies including `finance-mcp`. With `--editable`, restart after code edits and reinstall after entry-point changes.

<a id="from-package-to-running-agent"></a>

## 2. Check discovery in this environment {#verify}

These commands run locally without a service.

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

Use the entry-point name `auto-finance` in commands and configuration. See [the manifest](./manifest.md#entry) for distribution and import names.

## 3. Exercise the plugin with test data {#test}

Run the [plugin tests](../../../plugins/auto-finance/tests/test_auto_finance.py) to check feed isolation, duplicate delivery and revisions.

```bash
python -m pytest plugins/auto-finance/tests -q
```

<a id="declare-and-override-settings"></a>

## 4. Load the plugin in a service {#start}

Create `finance-demo.yaml` in the repository root to load the plugin with collection and its scheduled job disabled.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance: {enabled: false}
```

In terminal one, check for `ENABLED=yes` on `auto-finance`. Use an empty workspace to avoid processing prior messages. [Change ports](../troubleshooting.md#connection) if needed.

```bash
reme plugins list --config finance-demo.yaml
reme start config=finance-demo.yaml workspace_dir=.reme-shell-demo/finance
```

Leave the service running. Check health, agent status and the task template in terminal two.

```bash
reme health_check
reme manage_agent action=list agent_name=auto-finance
reme manage_agent action=get_task agent_name=auto-finance
```

Once the CLI finds the local service, its built-in HTTP and MCP clients can call the service without installing the agent plugin locally. This also applies to `reme list`, `reme upload` and `reme download`. A custom client backend still needs its own plugin in the CLI environment. Run `reme plugins list` to see plugins installed in that environment.

Expect `healthy` and the following agent state in a new workspace.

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

`ENABLED=yes` selects the plugin. `enabled=true` enables the agent. With `run_auto_finance.enabled=false`, no scheduled run starts, so the agent can stay idle.

## 5. Stop after the exercise {#stop}

For this exercise, press Ctrl+C in terminal one and wait for shutdown. Reuse the same configuration and workspace next time.

| Goal | Action |
| --- | --- |
| Pause only this agent | Run `reme manage_agent action=disable agent_name=auto-finance` on the live service. This cancels an active run. Use `action=enable` to resume. It leaves the disabled Job unchanged. |
| Start without the plugin | Remove its name from the plugin selection and startup arguments. Remove its `jobs.run_auto_finance` override too, then restart. |
| Uninstall locally | Deselect it first, then run `reme plugins uninstall auto-finance`. Review the prompt for the distribution that provides the entry point. |

Uninstalling leaves workspace memory in place. See [Backup and recovery](../backup.md) before moving or cleaning up data.

## Troubleshooting {#troubleshooting}

**Why does it say `not installed` after installation?** In the affected terminal, check that `python`, `pip` and `reme` use the same environment.

```bash
command -v python pip reme
pip show reme-auto-finance
```

**Why does validation by directory work but validation by name fail?** `reme plugins validate ./plugins/auto-finance` can read a source tree without installing it. Name-based validation needs the installed entry point in this environment. See [validation code](../../../reme/plugin/validation.py).

**Why does the file show `yes` but the server has no agent?** `list --config` reads the named file. Check the server’s configuration and port, and restart after edits. For a missing `manage_agent` command, check [permissions](../runtime.md). A storage-only plugin has no agent to list.

Continue to [Plugin manifest and configuration](./manifest.md) to see how the switches work. Before connecting live feeds and a model, review [Auto Finance](./auto-finance.md) and the permitted session directories.
