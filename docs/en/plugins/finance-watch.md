# Finance Watch

A private ReMe job reviews up to 20 news and calendar changes every five minutes alongside a market snapshot. The agent can write a note, send a reminder, do both or stay silent.

## Enable the example

Follow [plugin setup](./index.md) first. The package requires `finance-mcp>=0.2.2,<0.3`. For local development, install the matching checkout with `python -m pip install -e ../finance-mcp -e ./plugins/finance-watch`. Start with a separate configuration named `finance.yaml`.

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

## Data and storage

The plugin imports `cls` and `rolling` from `finance_mcp.components.news` and `binance` and `commodities` from `finance_mcp.components.market`. These providers return data in memory. ReMe runs the schedule, tracks cursors and retries, and saves state via its configured file system. It needs no Finance MCP service, scheduled jobs or data directory.

- CLS runs every five minutes. Fed and China News run every ten minutes, ECB and CoinDesk every fifteen, HKMA every thirty. NBS runs hourly and every five minutes within ten minutes of a scheduled release.
- NBS and FOMC calendars refresh at 06:05 Shanghai time. The agent sees upcoming dates through seven days ahead and changes to watched events. Date-only items and calendars cannot trigger breaking-news alerts.
- A rolling window of 1,441 consecutive BTCUSDT minute closes supplies five-minute and 24-hour changes. The previous two closed Shanghai days refresh at 00:05. Only the live change from the current Shanghai day’s open is used for the default BTC alert, strictly outside ±5% once per day.
- WTI and optional gold and silver daily prices refresh at 08:05 and 20:05. Set `FINANCE_METALS_ENABLED=1` for five-minute XAU and XAG snapshots and supply `GOLD_API_KEY` for UTC daily candles. The limit is ten history attempts per hour per ReMe workspace, including retries.

The initial rolling feed window covers the last hour or today for date-only notices. CLS starts five minutes back and resumes from its own cursor. Other rolling feeds cannot recover articles that have left the upstream list. `remefs://agents/finance_watch/inbox.json` holds cursors, pending messages, the minute window, daily summaries and quota counters. Market data is refreshed on retries.

On upgrade, the plugin migrates the old `finance_cls` cursor and unread messages in the same inbox. To keep using notes in `dream_global/finance/`, set the host's `global_dir` to `dream_global`. This setting applies to all global memory.

To use SQLite in a new workspace, merge this into the host configuration. It changes the default file system for the whole host. Existing data stays on its original backend.

```yaml
components:
  storage:
    watch_db:
      backend: sqlite
  file_system:
    default:
      storage: watch_db
```

An existing `remefs://agents/finance_watch/TASK.md` overrides the bundled instructions. Check the current task before changing it.
