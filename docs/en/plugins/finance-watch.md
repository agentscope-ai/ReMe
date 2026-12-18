# Finance Watch

This example combines CLS news and the current BTCUSDT daily candle. A private scheduled job checks every five minutes. Each run takes up to 20 unread news items and one price snapshot. The agent can write a note, send a reminder, do both or stay silent.

## Enable the example

Follow [plugin setup](./index.md) first. The package requires `finance-mcp>=0.2.1,<0.3`. Start with a separate configuration named `finance.yaml`.

```yaml
extends: default
plugins: [finance-watch]
jobs:
  manage_agent:
    steps:
      - backend: manage_agent_step
        agent_names: [auto_memory, dream_global, project_context_agent, finance_watch]
```

List overrides replace the inherited list. Preserve other enabled plugins and agents when editing an existing configuration. Review the [input directories and model settings](../configuration.md) before starting the service. Live operation contacts external data providers.

```bash
reme start config=finance.yaml workspace_dir=.reme-shell-demo/finance
```

From a second terminal, inspect the active task and pending reminders.

```bash
reme manage_agent action=get_task agent_name=finance_watch
reme manage_reminder action=list status=pending
```

Inspect the [manifest](https://github.com/agentscope-ai/ReMe/blob/main/plugins/finance-watch/src/reme_finance_watch/plugin.yaml) for the schedule and allowed tools. A failed batch keeps unread news for the next attempt. Price snapshots are sampled, so a change between samples can go unseen.
