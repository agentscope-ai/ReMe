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

Put registered implementations in `components/`, `steps/` or `tasks/` as needed. Keep shared data contracts in `schema/`. List only modules that define registered classes in `backends`.

For a new component type, put `base.py` and at least one concrete subclass under `components/<type>/`. See the [Skill catalog interface](../../../reme/plugins/context/components/skill_catalog/base.py) and its [local implementation](../../../reme/plugins/context/components/skill_catalog/local.py). When extending an existing type, inherit from the provider’s base class directly.

```yaml
requires:
  - context
backends:
  - components.agent
  - components.connector
```

The two names resolve relative to `reme_auto_finance`. List each module once and mark its implementations with `@register("name")`. A package can re-export classes with `import` and `__all__` in `__init__.py`. The registry collects each class from its defining module. See [a complete Step](./job_step.md#step).

When building or restoring a plan, the framework collects implementations from [`config.assembly.BACKENDS`](../../../app/src/config/assembly.py), `Application.backends` and the selected plugins’ `backends`. The framework and plugin manifests list module paths. The application supplies Python module objects. A Job can reference any registered Step, even if the framework has no default Job for it.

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

Create [the offline configuration](./index.md#start) at the repository root. Save `finance-interval.yaml` alongside `finance-demo.yaml` to change only the interval.

```yaml
extends: finance-demo.yaml
schedules:
  record:
    cron: "*/15 * * * *"
```

```bash
reme config check config=finance-interval.yaml
reme config explain config=finance-interval.yaml --path schedules.record.cron
reme config explain config=finance-interval.yaml --path jobs.run_auto_finance.enabled
```

Compare the two `source` fields. The schedule comes from `finance-interval.yaml` and specifies a 15-minute interval. The Job switch comes from `finance-demo.yaml`, where `false` keeps collection disabled.

## Selection and precedence {#priority}

`reme start` reads the packaged `default` preset. `config=finance-demo.yaml` selects that file. Here `extends` resolves the standalone configuration relative to the demo file. It inherits shared tools from `default` and removes the local collectors and memory agents. Omit `config=` and pass only `plugins` to skip the presets. Plugin lists from YAML files combine in order. An explicit CLI `plugins` list replaces the selection.

You can change the settings of a plugin Job’s Steps in your deployment. To use a different sequence of Step backends, give the new Job its own name.

## Startup errors {#errors}

Within an application, short names must be unique among Jobs, among schedules and within each type of backend or component instance. For example, if two plugins declare a schedule called `record`, startup fails. Rename the schedule in one plugin. To change the interval of an existing schedule, override `schedules.record.cron` as shown above.

[Discovery](../../../app/src/plugin/discovery.py) checks installed entry points. The [plugin manager](../../../app/src/plugin/manager.py) reports missing or circular dependencies with the dependency chain. [Plan validation](../../../app/src/config/compiler.py) checks registered names, settings and references. Check the selected configuration with `reme config check` before starting a worker.
