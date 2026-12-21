# Auto Finance

A private ReMe job reviews up to 20 news and calendar changes every five minutes alongside a market snapshot. The agent can write a note, send a reminder, do both or stay silent.

> Upgrading from `finance-watch`? Stop the service and back up the workspace. Change the plugin name to `auto-finance` and the agent name from `finance_watch` to `auto-finance`. Task overrides, enablement and inbox state do not migrate automatically. Review custom tasks and pauses before restarting to avoid duplicate collection or reminders.

## Start Auto Finance

With the plugin installed and the model configured, run this in the first terminal. Stop any existing ReMe service on the same port first.

```bash
reme start 'plugins=["auto-finance"]'
```

For the first run, install and validate the plugin from the repository root in a Python 3.11+ environment. This installs the published `finance-mcp>=0.2.2,<0.3` dependency automatically.

```bash
python -m pip install -e ".[core]" -e ./plugins/auto-finance
reme plugins validate auto-finance
```

Before starting, set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL_NAME` in your environment or project `.env`. The plugin uses the host model and contacts external news and market providers. The `default` preset also collects local Codex and Claude sessions and may send selected content to the model. To try only the financial feed, choose two new empty directories and use this alternative launch command. It still contacts financial data providers and the model.

```bash
mkdir -p .reme-shell-demo/input/codex .reme-shell-demo/input/claude
export REME_CODEX_SESSIONS="$PWD/.reme-shell-demo/input/codex"
export REME_CLAUDE_PROJECTS="$PWD/.reme-shell-demo/input/claude"
reme start 'plugins=["auto-finance"]' workspace_dir=.reme-shell-demo/finance-demo
```

## Verify and manage the agent

Open a second terminal in the same Python environment. The plugin and its agent share the name `auto-finance`.

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
reme manage_reminder action=list status=pending
```

The list should contain `auto-finance` and the three built-in agents. A new workspace starts with `enabled` set to `true`. The job runs every five minutes, so `running` can be `false` between batches.

Pause collection and processing with `disable`. The agent stays listed and can be enabled again.

```bash
reme manage_agent action=disable agent_name=auto-finance
reme manage_agent action=enable agent_name=auto-finance
```

For a custom configuration extending `default`, add `auto-finance` to the existing `plugins` list, keep other entries and restart. The `manage_agent` job discovers all Context Agents loaded in this application. To unload the plugin, remove it from the startup arguments or configuration and restart.

Inspect the [manifest](https://github.com/agentscope-ai/ReMe/blob/main/plugins/auto-finance/src/reme_auto_finance/plugin.yaml) for the schedule and allowed tools. A failed batch keeps unread news for the next attempt. Price snapshots are sampled, so a change between samples can go unseen.

### Check a running service

| Symptom | What to check |
| --- | --- |
| The plugin appears in `reme plugins list` but the agent is missing | The list checks local installation. Check the server’s Python environment, plugin selection and client port. The plugin uses the model, tools and `remy` inbox supplied by `default` |
| `enabled=true` and `running=false` | Normal between batches. Check logs at the next five-minute mark. The private `run_auto_finance` job stays off the public command list |
| No pending reminders | The default list shows pending reminders only. Use `reme manage_reminder action=list status=read` or `reme manage_reminder action=list status=cancelled` for other states. Check `get_task` for overrides and alert conditions. A successful batch may stay silent |
| Missing data or queued events | Check logs for `Skipping unavailable` and `Finance backlog`. Quotes can fail independently. The agent processes queued events in batches. `has_pending` indicates input awaiting acknowledgement |

## Data and storage

The plugin imports `cls` and `rolling` from `finance_mcp.components.news` and `binance` and `commodities` from `finance_mcp.components.market`. These providers return data in memory. ReMe runs the schedule, tracks cursors and retries, and saves state via its configured file system. It needs no Finance MCP service, scheduled jobs or data directory.

- CLS runs every five minutes. Fed and China News run every ten minutes, ECB and CoinDesk every fifteen, HKMA every thirty. NBS runs hourly and every five minutes within ten minutes of a scheduled release.
- NBS and FOMC calendars refresh at 06:05 Shanghai time. The agent sees upcoming dates through seven days ahead and changes to watched events. Date-only items and calendars cannot trigger breaking-news alerts.
- A rolling window of 1,441 consecutive BTCUSDT minute closes supplies five-minute and 24-hour changes. The previous two closed Shanghai days refresh at 00:05. Only the live change from the current Shanghai day’s open is used for the default BTC alert, strictly outside ±5% once per day.
- WTI and optional gold and silver daily prices refresh at 08:05 and 20:05. Set `FINANCE_METALS_ENABLED=1` for five-minute XAU and XAG snapshots and supply `GOLD_API_KEY` for UTC daily candles. The limit is ten history attempts per hour per ReMe workspace, including retries.

The initial rolling feed window covers the last hour or today for date-only notices. CLS starts five minutes back and resumes from its own cursor. Other rolling feeds cannot recover articles that have left the upstream list. `remefs://agents/auto-finance/inbox.json` holds cursors, pending messages, the minute window, daily summaries and quota counters. Each scheduled run samples market data once. Up to three attempts share that snapshot. If only acknowledgement fails, the remaining attempts retry that operation alone.

### Use SQLite

To use SQLite for the whole host in a fresh workspace, save the following as `finance.yaml`. Existing data stays on its original backend.

```yaml
extends: default
plugins: [auto-finance]
components:
  storage:
    finance_db:
      backend: sqlite
  file_system:
    default:
      storage: finance_db
```

Start the service with `reme start config=finance.yaml workspace_dir=.reme-shell-demo/finance`.

## Customize the task

Use `get_task` to read the effective instructions. The source is `default` for the packaged task or `workspace` for an override in `remefs://agents/auto-finance/TASK.md`. The template replaces the entire user message. Keep the `reme_read_inbox()` instruction and the placeholders `{path}` for the target file and `{current_time}` for Beijing time. Save the full edited task in a local `finance.md` and submit it from the second terminal.

```bash
reme manage_agent action=update_task agent_name=auto-finance < finance.md
```

The next batch uses the new task. To delete the override and follow the packaged task again, back it up first, then run `reme manage_agent action=reset_task agent_name=auto-finance`.

## Default reminders and workspace files

The [packaged task](https://github.com/agentscope-ai/ReMe/blob/main/plugins/auto-finance/src/reme_auto_finance/agent.yaml) asks the model to consider confirmed, broadly consequential financial or AI news published in the last hour. The agent recalculates `age_seconds` on each attempt. An edit leaves the original publication time in effect. Calendar entries, date-only notices and closed candles provide context. The BTC rule uses the current Shanghai day’s open as described above.

For qualifying events, the agent uses `manage_reminder(action="list", include_read_hours=24)` to check its pending reminders and those handled in the last 24 hours. The task asks the model to skip syndicated news and limit BTC alerts to one per Shanghai day. ReMe handles identical retries. Check delivery and read receipts separately.

| Logical path | Contents |
| --- | --- |
| `remefs://global/finance/OVERVIEW.md` | Notes and summary |
| `remefs://agents/auto-finance/TASK.md` | Optional task override |
| `remefs://agents/auto-finance/agent.json` | Stores `enabled` after the first change |
| `remefs://agents/auto-finance/inbox.json` | Cursors, queued events, market history and request counters |
| `remefs://agents/remy/inbox.json` | Pending reminders |
| `remefs://agents/remy/archive/*.jsonl` | Handled and cancelled reminders and subsequent receipts |
