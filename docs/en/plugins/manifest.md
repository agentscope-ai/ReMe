# Plugin manifest and configuration

The [first plugin exercise](./index.md) selected `plugins: [auto-finance]`. You didn’t specify a Python file or explain how to collect news. Where did ReMe get that information?

Follow three files in the Auto Finance example. The plugin author supplies the first two. The person running the service controls the third.

| File | What it controls | When to edit it |
| --- | --- | --- |
| [pyproject.toml](../../../plugins/auto-finance/pyproject.toml) | How ReMe finds the installed package | Change its name, dependencies or packaged files |
| [plugin.yaml](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | What the plugin provides and how the pieces work together | Add implementations or change defaults for users |
| [finance-demo.yaml](./index.md#start) | Which plugins this service loads and what to override | Change a switch or schedule for one deployment |

## 1. How does ReMe find the package? {#entry}

Open `pyproject.toml` in `plugins/auto-finance/`. Here are the lines relevant to discovery and package files.

```toml
[project]
name = "reme-auto-finance"

[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"

[tool.setuptools.package-data]
reme_auto_finance = ["*.yaml"]
```

- `reme-auto-finance` is the distribution name. Locate the installation with `python -m pip show reme-auto-finance`.
- `auto-finance` is the entry point. Put it in `plugins` and ReMe [looks it up](../../../reme/core/entry_point.py) in the current Python environment.
- `reme_auto_finance` on the right is the Python package containing `plugin.yaml`. Put only the package name here. Classes belong in the next step.
- `*.yaml` includes `plugin.yaml` and [agent.yaml](../../../plugins/auto-finance/src/reme_auto_finance/agent.yaml) in the distribution. The first describes the plugin. The second includes agent instructions.

Reinstall after renaming an entry point. Renaming a source directory alone leaves the installed metadata unchanged.

## 2. Read the two parts of plugin.yaml {#manifest}

The [manifest parser](../../../reme/plugin/manifest.py) accepts two optional top-level fields. `backends` names implementations. `application_defaults` wires them together. The following excerpts omit unrelated settings.

### Who does the work? {#backends}

```yaml
backends:
  finance_sources: reme_auto_finance.connector:FinanceConnector
  auto-finance: reme_auto_finance.agent:FinanceAgent
```

For `backend: finance_sources`, ReMe looks for the `FinanceConnector` class in the `reme_auto_finance.connector` module. The colon separates module and class. See [connector.py](../../../plugins/auto-finance/src/reme_auto_finance/connector.py) for data collection and [agent.py](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) for the agent.

### How do the pieces work together? {#defaults}

```yaml
application_defaults:
  components:
    connector:
      finance_sources:
        backend: finance_sources
    inbox:
      auto-finance: {backend: message, min_items: 1}
    context_agent:
      auto-finance:
        backend: auto-finance
        personal_agent_id: remy
  jobs:
    run_auto_finance:
      backend: cron
      cron: "*/5 * * * *"
      steps:
        - {backend: collect_connector_step, connector: finance_sources, inbox: auto-finance}
        - {backend: run_context_agent_step, context_agent: auto-finance}
```

Read upward from `steps`. Suppose an announcement moves a release from Friday to Monday.

1. `run_auto_finance` runs every five minutes by default. Its first step uses the connector named `finance_sources` to collect data and send new messages to the `auto-finance` inbox.
2. The second step invokes the `auto-finance` agent. With `min_items: 1`, one input meets the threshold. Processing still needs a Job run.
3. The agent can update the date in memory. If the change deserves attention, it can also send a [reminder](../reminder.md) to `remy`. Writing a note and sending a reminder are separate decisions.

Notice the two uses of `finance_sources`. The key under `connector` names the instance. The value of `backend` selects its implementation. If you rename the instance to `morning_news`, change the first step to `connector: morning_news` and keep `backend: finance_sources`.

## 3. Change the schedule for your service {#override}

Suppose you want a ten-minute interval. [Install the plugin](./index.md#install), then save the following as `finance-demo.yaml` at the checkout root. Keep the Job disabled while inspecting the configuration.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance:
    enabled: false
    cron: "*/10 * * * *"
```

Run the following in the same Python environment. It imports the plugin and prints the merged switch, schedule and steps. It does not start a service or wait for a scheduled run.

```bash
python - <<'PY'
from reme.config import resolve_app_config
from reme.plugin import resolve_plugin_runtime

config = resolve_app_config(config="finance-demo.yaml", log_config=False)
merged = resolve_plugin_runtime(config).config
job = merged["jobs"]["run_auto_finance"]
print(job["enabled"], job["cron"])
print([step["backend"] for step in job["steps"]])
PY
```

```text
False */10 * * * *
['collect_connector_step', 'run_context_agent_step']
```

`False` means the Job remains disabled. The interval is now ten minutes and both steps remain. Remove only the `cron` line and run the check again to see the five-minute default.

For a live run, follow [Auto Finance](./auto-finance.md) to configure the model and feeds. Set `run_auto_finance.enabled` to `true` and restart. Both chat watchers can stay off.

## 4. Which setting wins? {#priority}

The [plugin manager](../../../reme/plugin/manager.py) merges defaults in `plugins` order, then applies the resolved ReMe configuration. Later values win for ordinary settings.

| Order | What happens |
| --- | --- |
| Plugin defaults | Later plugins win for overlapping values |
| Preset and user YAML | Resolve `extends` first, then apply the current file |
| Startup arguments | Overrides apply to this launch. Omit them next time to use the file settings |

Three details of the [merge rules](../../../reme/config/loader.py) matter in practice.

- **Mappings usually keep untouched keys.** Changing `cron` left `steps` in place.
- **Lists replace the previous list.** Supplying only the second step removes the first. The same applies to `plugins` and `job_tools`.
- **Switching a component backend drops the previous implementation’s settings.** Check the new connection options when changing storage.

## Where to look when something fails {#errors}

| Symptom | First check |
| --- | --- |
| `is not installed` | Run `reme plugins list` in the server environment and [check the name and interpreter](./index.md#troubleshooting). |
| `requires a package-only entry point` | Point the entry at a package and put `module:class` under `backends`. Reinstall. |
| `unknown keys` | Check indentation in `plugin.yaml`. Both `components` and `jobs` belong under `application_defaults`. |
| `cannot load backend` | Check module, class and dependencies. Rerun `reme plugins validate auto-finance` in the same environment. |
| Plugins work separately but conflict together | Look for repeated plugin names or [duplicate backends of the same component type](../../../reme/core/registry.py). Configuration precedence cannot resolve registration conflicts. |

Choose one example. For a small first plugin, [add a command](./job_step.md). For new inputs, decide between [conversation logs](./harness_connector.md) and [business events](./domain_context_agent.md). For existing files in a separate system, [connect a storage backend](./storage_backend.md).
