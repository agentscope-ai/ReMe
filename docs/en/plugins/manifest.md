# Plugin manifest and configuration

ReMe resolves the `auto-finance` entry point to a Python package, then merges plugin defaults with service settings. Three files control the result.

| File | What it controls | When to edit it |
| --- | --- | --- |
| [pyproject.toml](../../../plugins/auto-finance/pyproject.toml) | How ReMe finds the installed package | Change its name, dependencies or packaged files |
| [plugin.yaml](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | What the plugin provides and how the pieces work together | Add implementations or change defaults for users |
| [finance-demo.yaml](./index.md#start) | Which plugins this service loads and what to override | Change a switch or schedule for one deployment |

## 1. How does ReMe find the package? {#entry}

These [`pyproject.toml`](../../../plugins/auto-finance/pyproject.toml) entries control discovery and packaging.

```toml
[project]
name = "reme-auto-finance"

[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"

[tool.setuptools.package-data]
reme_auto_finance = ["*.yaml"]
```

- `reme-auto-finance` is the distribution. Locate it with `python -m pip show reme-auto-finance`.
- `auto-finance` is the [entry point ReMe discovers](../../../reme/plugin/installed.py). Reinstall after changing it.
- `reme_auto_finance` is the import package. `*.yaml` includes the manifest and [task template](../../../plugins/auto-finance/src/reme_auto_finance/agent.yaml) in the wheel.

## 2. Read the two parts of plugin.yaml {#manifest}

The [manifest parser](../../../reme/plugin/manifest.py) accepts two optional top-level fields. `backends` names implementations. `application_defaults` wires them together. The following excerpts omit unrelated settings.

### Who does the work? {#backends}

```yaml
backends:
  finance_sources: reme_auto_finance.connector:FinanceConnector
  auto-finance: reme_auto_finance.agent:FinanceAgent
```

`backend: finance_sources` resolves to `FinanceConnector` in [`connector.py`](../../../plugins/auto-finance/src/reme_auto_finance/connector.py). The other entry identifies the agent in [`agent.py`](../../../plugins/auto-finance/src/reme_auto_finance/agent.py).

Declare plugin backends in `plugin.yaml`. Only applications that enable the plugin receive them. The built-in registry is frozen before the package loads, so an `@R.register(...)` decorator in a plugin raises an error.

### How do the pieces work together? {#defaults}

```yaml
application_defaults:
  components:
    connector:
      finance_sources:
        backend: finance_sources
        inbox: auto-finance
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
        - {backend: collect_connector_step, connector: finance_sources}
        - {backend: run_context_agent_step, context_agent: auto-finance}
```

Every five minutes `run_auto_finance` collects events, then asks the agent to read the inbox. With `min_items: 1`, one item qualifies. The agent can update notes and [notify](../reminder.md) `remy` when needed.

`connector: finance_sources` selects an instance. `backend: finance_sources` selects its implementation. Renaming the instance to `morning_news` changes the step’s `connector` and leaves `backend` intact.

## 3. Change the schedule for your service {#override}

[Install the plugin](./index.md#install) and update `finance-demo.yaml` at the repository root. Keep the job disabled while checking the ten-minute schedule.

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

Inspect the merged settings in the same environment without starting a service.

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
