# Plugin manifest and configuration

## Discovery {#entry}

A ReMe plugin has one `plugin.yaml` next to its Python package entry. Use [package metadata](../../../plugins/auto-finance/pyproject.toml) for its name and version. Built-ins share the ReMe distribution version.

```toml
[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"
```

## Read the manifest {#manifest}

`requires` lists direct dependencies. ReMe resolves dependencies before importing the declared modules. Each dependency is loaded once with its components, Jobs and schedules.

### Register implementations {#backends}

Put registered implementations in `components/`, `steps/` or `tasks/`. Keep component base classes with their backends and private helpers beside the backend that uses them. List only modules that define registered classes in `backends`.

```yaml
requires:
  - context-agent
backends:
  - components.agent
  - components.connector
```

The two names resolve relative to `reme_auto_finance`. List each module once and mark its implementations with `@register("name")`. A package can re-export classes with `import` and `__all__` in `__init__.py`. The registry collects each class from its defining module. See [a complete Step](./job_step.md#step).

When building or restoring a plan, the framework collects implementations from [`builtin.backends`](../../../reme/app/builtin/manifest.py), `Application.backends` and the selected plugins’ `backends`. The framework and plugin manifests list module paths. The application supplies Python module objects. A Job can reference any registered Step, even if the framework has no default Job for it.

### Where do the files go? {#layout}

In [Auto Finance](../../../plugins/auto-finance/src/reme_auto_finance/), start at the package named by the entry point.

```text
reme_auto_finance/
├── plugin.yaml
├── components/
│   ├── agent.py
│   ├── agent.yaml
│   └── connector.py
└── sources/
    ├── cls.py
    ├── http.py
    └── …
```

The manifest registers the agent and connector. The agent reads its task from the adjacent YAML file. The connector calls ordinary Python clients in `sources/`. Add `steps/` for a [custom Job](./job_step.md) or `tasks/` for standalone Tasks only when the plugin defines them. Include the subpackages and data files in the [wheel](./testing.md#wheel).

### Configure instances {#defaults}

Only `components`, `jobs` and `schedules` belong under `defaults`. This excerpt from the [manifest](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) shows how a schedule calls a Job. Its Steps name their dependencies under `refs`. Component and Step options belong under `settings`.

```yaml
defaults:
  jobs:
    run_auto_finance:
      expose: false
      steps:
        - backend: collect_connector_step
          refs:
            connector: finance_sources
        - backend: run_context_agent_step
          refs:
            context_agent: auto-finance
  schedules:
    record:
      job: run_auto_finance
      cron: "*/5 * * * *"
```

## Override a setting {#override}

Save `finance-demo.yaml`. Keep the exercise offline while checking the schedule.

```yaml
plugins:
  - auto-finance
jobs:
  auto-finance.run_auto_finance:
    enabled: false
schedules:
  auto-finance.record:
    cron: "*/15 * * * *"
```

```bash
reme config check config=finance-demo.yaml
reme config explain config=finance-demo.yaml --path schedules.auto-finance.record.cron
```

## Selection and precedence {#priority}

`reme start` reads the packaged `default` preset. `config=finance-demo.yaml` selects that file. Use `extends: default` in a file to include the default plugins, or pass `config=default,finance-demo.yaml`. Plugin lists from YAML files combine in order. An explicit CLI `plugins` list replaces the selection. Use fully qualified names such as `auto-finance.record` when names collide.

## Startup errors {#errors}

[Discovery](../../../reme/app/plugin/discovery.py) checks installed entry points. The [plugin manager](../../../reme/app/plugin/manager.py) reports missing or circular dependencies with the dependency chain. [Plan validation](../../../reme/app/config/plan.py) checks registered names, settings and references. Check the selected configuration with `reme config check` before starting a worker.
