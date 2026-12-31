# Run your first plugin

Use [Auto Finance](./auto-finance.md) to check discovery, load its packaged task and verify that disabling polling leaves the agent visible. The exercise needs no market data or model calls.

## Install {#install}

At the repository root in an isolated Python 3.11+ environment, install the trusted package.

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
```

## Check discovery {#verify}

```bash
reme plugin list
reme plugin list name=auto-finance
```

The [manifest](./manifest.md) declares one direct dependency, `context`. The CLI shows `selected` for plugins listed explicitly in the chosen configuration. A dependency can be active with `selected=false`. Use `reme config explain` on the same configuration to inspect the resolved plan.

## Run the offline tests {#test}

Run the [offline test suite](./testing.md#tests) to verify corrections, retries and deduplication before connecting a source.

## Load a plugin {#start}

Save `finance-demo.yaml` alongside the repository README. The demo extends the [standalone configuration](../../../plugins/auto-finance/finance.yaml) and disables financial polling. Only the finance agent appears in `manage_agent`. Local session and screen capture stay off. Use a fresh workspace for this offline check.

```yaml
extends: plugins/auto-finance/finance.yaml
jobs:
  run_auto_finance:
    enabled: false
```

```bash
reme config check config=finance-demo.yaml
reme config explain config=finance-demo.yaml
reme start config=finance-demo.yaml workspace.root=.reme-shell-demo/finance
```

In a second terminal, check which agents were loaded and inspect the default task.

```bash
reme health_check
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
```

`auto-finance` can be enabled even with its collection Job off. To see where each setting belongs, read the [manifest guide](./manifest.md).

## Stop and remove {#stop}

Stop with Ctrl+C. Run `reme start 'plugins=["file-system"]'` to start a file service without Auto Finance. To remove the distribution from the current environment, run `python -m pip uninstall reme-auto-finance`. Workspace files stay in place.

## Troubleshooting {#troubleshooting}

Use `python -m pip show reme-auto-finance` to check the active installation. If the entry is missing, inspect the [wheel](./testing.md#wheel). If startup fails, follow the dependency chain in the error and inspect the [manifest](./manifest.md#errors).
