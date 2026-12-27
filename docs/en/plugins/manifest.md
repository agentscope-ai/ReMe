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

```yaml
requires:
  - context-agent
backends:
  - agent
  - connector
```

The two names resolve relative to `reme_auto_finance`. Declare classes in those modules with `@register("name")`. Importing a class from another file does not register it a second time. See [a complete Step](./job_step.md#step).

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

[Discovery](../../../app/plugin/discovery.py) checks installed entry points. The [plugin manager](../../../app/plugin/manager.py) reports missing or circular dependencies with the dependency chain. [Plan validation](../../../app/config/plan.py) checks registered names, settings and references. Check the selected configuration with `reme config check` before starting a worker.
