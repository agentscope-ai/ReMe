# Auto Finance

Suppose a meeting moves from Wednesday to Friday. You want the new date recorded. An alert about a decision would be premature. Once an official statement arrives, the agent can assess what changed.

Auto Finance is an optional ReMe plugin. It checks news, calendars and prices, maintains topic notes and sends relevant reminders to the `remy` inbox. Select the installed plugin when starting ReMe.

## Follow a rescheduled meeting

Start at the repository root in a Python 3.11+ virtual environment. The tests use simulated time and data without a model key or market account. Installing dependencies needs network access. No separate Finance MCP service is needed.

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
reme plugins validate auto-finance
python -m pytest plugins/auto-finance/tests -q \
  -k "schedule_times_and_rescheduled_events or same_source_revision"
```

Look for `2 passed`. The [first scenario](../../../plugins/auto-finance/tests/test_auto_finance.py) checks the changed date in the agent's input. The second repeats a bulletin and then supplies a correction. The old version should appear only once and the correction should still get through.

| Where to look | What happens |
| --- | --- |
| [Manifest](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | `run_auto_finance` collects before review. A single new message is eligible with `min_items: 1`. |
| [Connector](../../../plugins/auto-finance/src/reme_auto_finance/connector.py) | Track progress per source. A reschedule carries a new `scheduled_at` date. |
| [Markets](../../../plugins/auto-finance/src/reme_auto_finance/market.py) and [agent](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) | Combine available prices and events. Prices can update even without fresh news. |
| [Default task](../../../plugins/auto-finance/src/reme_auto_finance/agent.yaml) | Ask the model to distinguish plans from outcomes, revise related notes and alert only when warranted. |

**The tests establish that the updated date reaches the agent.** Inspect generated notes separately to check the model's edits. For a packaging exercise, continue to [plugin testing and packaging](./testing.md).

## Start Auto Finance

If you just finished [the first plugin exercise](./index.md#start), stop the practice server and keep `finance-demo.yaml`. Create `finance-live.yaml` separately. Both disable chat collection. Only the live configuration polls external providers.

> Upgrading from `finance-watch`? Stop the service and back up the workspace. Change the plugin name to `auto-finance` and the agent name from `finance_watch` to `auto-finance`. Task overrides, enablement and inbox state do not migrate automatically. Review custom tasks and pauses before restarting to avoid duplicate collection or reminders.

For live data, set `LLM_API_KEY` and `LLM_BASE_URL` in the environment or project `.env`. The default Codex backend needs a Responses API endpoint. Choose a model with `LLM_MODEL_NAME`. For service use alone, replace `[core,dev]` with `[core]` during installation.

Save this configuration as `finance-live.yaml`. Selected material goes to the model. Choose an empty workspace to avoid any pending messages.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
```

Start the service in terminal one and leave it running. If the port is taken, stop the previous instance or choose a different port.

```bash
reme start config=finance-live.yaml workspace_dir=.reme-shell-demo/finance-live
```

To also collect new Codex and Claude Code conversations, use `reme start 'plugins=["auto-finance"]'` instead. The default preset sends selected session content to the model.

## Verify and manage the agent

Open a second terminal in the same Python environment. The plugin and its agent share the name `auto-finance`.

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
reme list_context type=plugin agent_name=auto-finance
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

Check the active instructions with `get_task` and inspect the summary with `list_context`. A fresh workspace may be empty. For a reschedule, check whether the summary separates plans from results. An empty reminder list can be appropriate.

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

Collection normally queues up to 20 changes at a time. If providers return 23, the next poll takes the remaining three from `backlog` first. The inbox separately retains unacknowledged messages and admits new ones. Review batches default to at most five items, subject to a byte limit.

The initial rolling feed window covers the last hour or today for date-only notices. CLS starts five minutes back and resumes from its own cursor. Other rolling feeds cannot recover articles that have left the upstream list. `remefs://agents/plugin/auto-finance/inbox.json` holds cursors, pending messages, the minute window, daily summaries and quota counters. Each scheduled run samples market data once. Up to three attempts share that snapshot. If only acknowledgement fails, the remaining attempts retry that operation alone.

### Use SQLite

To use SQLite for the whole host in a fresh workspace, save the following as `finance.yaml`. Existing data stays on its original backend.

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
components:
  storage:
    finance_db:
      backend: sqlite
  file_system:
    default:
      storage: finance_db
```

Start the service with `reme start config=finance.yaml workspace_dir=.reme-shell-demo/finance-sqlite`.

## Customize the task

Use `get_task` to read the effective instructions. The source is `default` for the packaged task or `workspace` for an override in `remefs://agents/plugin/auto-finance/TASK.md`. The template replaces the entire user message. The inherited system prompt already requires `read_inbox`. Keep the other rules and use `{memory_dir}` for the assigned directory, `{path}` for its summary or `{agent_name}` for the plugin instance. Save the full edited task in a local `finance.md` and submit it from the second terminal.

```bash
reme manage_agent action=update_task agent_name=auto-finance < finance.md
```

The next batch uses the new task. To delete the override and follow the packaged task again, back it up first, then run `reme manage_agent action=reset_task agent_name=auto-finance`.

## Default reminders and workspace files

The [packaged task](https://github.com/agentscope-ai/ReMe/blob/main/plugins/auto-finance/src/reme_auto_finance/agent.yaml) asks the model to consider confirmed, broadly consequential financial or AI news published in the last hour. The agent recalculates `age_seconds` when preparing a batch. An edit leaves the original publication time in effect. Calendar entries, date-only notices and closed candles provide context. The BTC rule uses the current Shanghai day’s open as described above.

For qualifying events, the agent uses `manage_reminder(action="list", include_read_hours=24)` to check its pending reminders and those handled in the last 24 hours. The task asks the model to skip syndicated news and limit BTC alerts to one per Shanghai day. ReMe handles identical retries. Check delivery and read receipts separately.

| Logical path | Contents |
| --- | --- |
| `remefs://plugin/auto-finance/SUMMARY.md` | Markdown summary for `reme list_context type=plugin agent_name=auto-finance`. Topics sit beside it. |
| `remefs://agents/plugin/auto-finance/TASK.md` | Optional task override |
| `remefs://agents/plugin/auto-finance/agent.json` | Stores `enabled` after the first change |
| `remefs://agents/plugin/auto-finance/inbox.json` | Cursors, queued events, market history and request counters |
| `remefs://agents/remy/inbox.json` | Pending reminders |
| `remefs://agents/remy/archive/*.jsonl` | Handled and cancelled reminders and subsequent receipts |
