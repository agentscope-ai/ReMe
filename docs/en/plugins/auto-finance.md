# Auto Finance

A meeting moves from Wednesday to Friday. Update the date now and assess the decision when it is published. Auto Finance is an optional ReMe plugin that checks news, calendars and prices, maintains topic notes and sends reminders to the `remy` inbox.

Install `reme-auto-finance` separately. Selecting only `auto-finance` loads `context-agent`, `context` and `file-system` as dependencies. It leaves local session and screenshot collectors off. The [offline setup](./index.md#start) also disables the scheduled finance Job.

## Follow a rescheduled meeting

Use Python 3.11+ at the repository root. Installation needs a network connection. Tests use simulated time and data without a model key or market account.

```bash
pip install -e ".[core,dev,python]" -e ./plugins/auto-finance
reme config check 'plugins=["auto-finance"]'
python -m pytest plugins/auto-finance/tests -q \
  -k "schedule_times_and_rescheduled_events or same_source_revision"
```

Look for `2 passed`. The [two tests](../../../plugins/auto-finance/tests/test_auto_finance.py) check that a rescheduled date and a corrected bulletin reach the agent, and that the same revision arrives only once. Inspect generated notes separately to evaluate the model.

| Where to look | What happens |
| --- | --- |
| [Manifest](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | `run_auto_finance` collects before review. A single new message is eligible with `min_items: 1`. |
| [Connector](../../../plugins/auto-finance/src/reme_auto_finance/components/connector.py) | Track progress per source. A reschedule carries a new `scheduled_at` date. |
| [Markets](../../../plugins/auto-finance/src/reme_auto_finance/sources/market.py) and [agent](../../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) | Combine available prices and events. Prices can update even without fresh news. |
| [Default task](../../../plugins/auto-finance/src/reme_auto_finance/components/agent.yaml) | Ask the model to distinguish plans from outcomes, revise related notes and alert only when warranted. |

If you only need the packaging steps, skip to [testing and packaging](./testing.md).

## Start Auto Finance

Stop the [practice service](./index.md#start) and keep `finance-demo.yaml`. Save the configuration below as `finance-live.yaml`. It polls live sources and sends selected material to the model. Codex and Claude Code session collection stays off.

Set `LLM_API_KEY` and `LLM_BASE_URL` in the environment or the project `.env`. The default Codex backend needs a Responses API endpoint. Use `LLM_MODEL_NAME` to select the model.

```yaml
plugins:
  - auto-finance
```

Start with a fresh workspace in terminal one. Leave the service running.

```bash
reme start config=finance-live.yaml workspace.root=.reme-shell-demo/finance-live
```

For an existing configuration extending `default`, append `auto-finance` to `plugins`, check which sessions it collects and restart. See [plugin management](./index.md) to unload or uninstall it.

## Verify and manage the agent

Use the same Python environment in terminal two. Check the agent and active task, then inspect its summary and pending reminders.

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
reme list_context type=plugin agent_name=auto-finance
reme reminder_inbox action=list status=pending
```

In a new workspace, expect only `auto-finance`. Look for `enabled=true`. Summaries and reminders may be empty before the first run.

To pause collection and review, run `reme manage_agent action=disable agent_name=auto-finance`. Change `disable` to `enable` when ready to resume.

### Check a running service

For the rescheduled meeting, check that the summary gives the new date and keeps the decision open. A schedule change alone may warrant no alert.

| Symptom | What to check |
| --- | --- |
| The plugin appears in `reme plugin list` but the agent is missing | The list checks local installation. Check the server’s Python environment, plugin selection and client port. The plugin uses the model, tools and `remy` inbox supplied by `context-agent` and its dependencies |
| `enabled=true` and `running=false` | Normal between batches. Check logs at the next five-minute mark. The private `run_auto_finance` job stays off the public command list |
| No pending reminders | The default list shows pending reminders only. Use `reme reminder_inbox action=list status=read` or `reme reminder_inbox action=list status=cancelled` for other states. Check `get_task` for overrides and alert conditions. A successful batch may stay silent |
| Missing data or queued events | Check logs for `Skipping unavailable` and `Finance backlog`. Quotes can fail independently. The agent processes queued events in batches. `has_pending` indicates input awaiting acknowledgement |

## Data and storage

Every five minutes `run_auto_finance` collects news and calendar changes, then passes them to the agent with available prices. The plugin [reads each source directly](../../../plugins/auto-finance/src/reme_auto_finance/sources/) and retries transient network errors. ReMe schedules the job and saves each batch with its cursor in the inbox. No other service is needed. Times below use Beijing time.

- CLS runs every five minutes. Fed and China News run every ten minutes, ECB and CoinDesk every fifteen, HKMA every thirty. NBS runs hourly and every five minutes within ten minutes of a scheduled release.
- NBS and FOMC calendars refresh at 06:05 Shanghai time. The agent sees upcoming dates through seven days ahead and changes to watched events. Date-only items and calendars cannot trigger breaking-news alerts.
- A rolling window of 1,441 consecutive BTCUSDT minute closes supplies five-minute and 24-hour changes. The previous two closed Shanghai days refresh at 00:05. The live daily candle supplies the change since today's open.
- WTI and optional gold and silver daily prices refresh at 08:05 and 20:05. Set `FINANCE_METALS_ENABLED=1` for five-minute XAU and XAG snapshots and supply `GOLD_API_KEY` for UTC daily candles. The limit is ten history attempts per hour per ReMe workspace, including retries.

Collection normally queues up to 20 changes at a time. If providers return 23, the next poll takes the remaining three from `backlog` first. The inbox separately retains unacknowledged messages and admits new ones. Review batches default to at most five items, subject to a byte limit.

The initial rolling feed window covers the last hour or today for date-only notices. CLS starts five minutes back and resumes from its own cursor. Other rolling feeds cannot recover articles that have left the upstream list. `remefs://agents/plugin/auto-finance/inbox.json` holds cursors, pending messages, the minute window, daily summaries and quota counters. Each scheduled run samples market data once. Up to three attempts share that snapshot. If only acknowledgement fails, the remaining attempts retry that operation alone.

For rolling feeds other than CLS, a partial list keeps missing IDs and content digests for an hour after their last observation, or through that Beijing day for date-only sources. This includes headlines skipped on the first poll. A revision to the same ID is delivered again. Calendar entries stay through their scheduled day. If the inbox exceeds the workspace file budget, the page and its cursor remain uncommitted for retry.

### Use SQLite

To use SQLite for the entire service, create `finance.yaml` beside `finance-live.yaml` and extend that file.

```yaml
extends: finance-live.yaml
components:
  storage:
    finance_db:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: finance_db
```

Stop the previous service. Run `reme start config=finance.yaml workspace.root=.reme-shell-demo/finance-sqlite`. Existing data stays on its original backend.

## Customize the task

In `get_task`, `source=default` selects the packaged task and `source=workspace` selects `TASK.md`. To edit a threshold, save the complete task as `finance.md`. Keep the other rules and placeholders. `{memory_dir}` is the memory directory, `{path}` the summary path and `{agent_name}` the plugin instance.

Submit the full replacement from terminal two. It takes effect on the next batch.

```bash
reme manage_agent action=update_task agent_name=auto-finance < finance.md
```

To return to the packaged task, back up the override first. Delete it with `reme manage_agent action=reset_task agent_name=auto-finance`.

## Default reminders and workspace files

The [packaged task](../../../plugins/auto-finance/src/reme_auto_finance/components/agent.yaml) asks the model to write notes in Chinese and consider P1 reminders with a time and source for two kinds of events.

- Confirmed events affecting markets broadly or changing the AI industry, with `0 ≤ age_seconds ≤ 3600`. The agent measures age from first publication. Edits do not reset it. Calendar entries, date-only notices, closed candles and metal quotes provide background.
- An absolute BTCUSDT change strictly above 5% from the current Beijing day’s open. Exactly 5% does not qualify.

Before sending, the model should use `reminder_inbox(action="list", include_read_hours=24)` to compare pending reminders and those handled in the last 24 hours. It should skip syndicated stories and send at most one price alert per Beijing day, even on reversals. ReMe handles identical retries. Check delivery and read receipts separately.

| Logical path | Contents |
| --- | --- |
| `remefs://plugin/auto-finance/SUMMARY.md` | Markdown summary for `reme list_context type=plugin agent_name=auto-finance`. Topics sit beside it. |
| `remefs://agents/plugin/auto-finance/TASK.md` | Optional task override |
| `remefs://agents/plugin/auto-finance/agent.json` | Stores `enabled` after the first change |
| `remefs://agents/plugin/auto-finance/inbox.json` | Cursors, queued events, market history and request counters |
| `remefs://agents/remy/inbox.json` | Pending reminders |
| `remefs://agents/remy/archive/*.jsonl` | Handled and cancelled reminders and subsequent receipts |
