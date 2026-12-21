# Plugin developer guide

| Goal | Starting point | What you reuse |
| --- | --- | --- |
| Read a new coding agent’s logs | [Harness Connector](./harness_connector.md) | Inboxes, session overviews and project memory |
| Turn domain events into useful memory | [Domain Context Agent](./domain_context_agent.md) | Tools, files, scheduling and reminders |
| Give an existing agent access | [Skill and CLI](../integration.md) | No plugin required |

![Add a source or process domain events](../../figure/reme5/plugins.svg)

## Run an example

Use an isolated Python 3.11+ environment at the repository root. Installation runs build code and validation imports plugin backends. Only use trusted packages. Auto Finance pulls in the published `finance-mcp>=0.2.2,<0.3` dependency.

```bash
python -m pip install -e ".[core,dev]"
reme plugins install --editable ./plugins/auto-finance
reme plugins validate auto-finance
reme plugins show auto-finance
python -m pytest plugins/auto-finance/tests -q
```

Expect `show` to list the `reme_auto_finance` entry point and the `run_auto_finance` job. Tests use synthetic data. Before starting the service, [configure the model and session sources](./auto-finance.md). The default preset reads local Codex and Claude sessions.

Installed plugins are off by default. Select the plugin when starting the service in the first terminal.

```bash
reme start 'plugins=["auto-finance"]'
```

Run `reme manage_agent action=list` in a second terminal. Expect `auto-finance` alongside three built-in agents. Only plugins that contribute a Context Agent can add to this list.

## From package to running agent

| What to check | Command | What it tells you |
| --- | --- | --- |
| Local source | `reme plugins validate ./plugins/auto-finance` | Checks manifest, backend imports, registration and configuration with the default preset |
| Current Python environment | `reme plugins list` | Installed plugins and their distributions |
| Manifest | `reme plugins show auto-finance --json` | Entry point, backends and default jobs |
| One config file | `reme plugins list --config finance.yaml` | Which installed plugins the file selects |
| Live service | `reme manage_agent action=list agent_name=auto-finance` | Whether the agent is loaded, enabled, running or has pending work |

All `reme plugins` commands run locally. Validation leaves schedules off. The `--config` flag reads the named file and cannot see another process’s launch arguments.

### Declare and override settings

1. In `pyproject.toml`, map the entry name `auto-finance` to the Python package `reme_auto_finance` under `[project.entry-points."reme.plugins"]`. Its distribution is `reme-auto-finance`. Point the entry at the package, declare backend classes in `plugin.yaml` and include the YAML files in the wheel.
2. `backends` maps names to `module:Class` targets. Registration stays local to the application. Choose distinct backend names within each component type to avoid conflicts.
3. `application_defaults` supplies components and jobs. Plugins merge in `plugins` order. Later defaults override earlier values, host configuration takes precedence over plugin defaults and command-line options override file settings. Mappings generally merge by key. Lists replace earlier lists in full.

Save this example as `finance.yaml` to process a batch every ten minutes. Keep any other plugins you use in the list.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  run_auto_finance:
    cron: "*/10 * * * *"
```

Check the selection with `reme plugins list --config finance.yaml`. Stop the previous service and run `reme start config=finance.yaml`. To pause the agent, use `reme manage_agent action=disable agent_name=auto-finance`. Resume with `action=enable`. To uninstall, remove the plugin name from the launch arguments or configuration, restart, then run `reme plugins uninstall auto-finance`. This removes the entire distribution that provides the entry.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Local validation passes but startup reports a missing plugin | Run `reme plugins list` in the same environment. Validating a directory leaves it uninstalled |
| The wheel lacks a manifest or default task | Run `reme plugins validate auto-finance` outside the checkout and inspect the task with `get_task`. Include the manifest and templates in `package-data` |
| The file enables a plugin but its agent is missing | Check the port, restart the service with the intended plugin list and check that `service.jobs` allows `manage_agent`. Management requires full workspace access |
| You only need a new session source | Configure recipients in the [Harness tutorial](./harness_connector.md). Agent discovery and session routing are independent |
