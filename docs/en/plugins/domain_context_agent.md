# Contribute a Domain Context Agent

Suppose a source frequently revises its reports. Which updates merit a note? Does a correction invalidate an earlier conclusion? Does anyone need to act now? Express these decisions in the domain task. Keep evidence collection separate.

## Trace one Finance Watch run

The [manifest](https://github.com/agentscope-ai/ReMe/blob/main/plugins/finance-watch/src/reme_finance_watch/plugin.yaml) schedules the private `run_finance_watch` job every five minutes. Follow the two steps in order.

| Implementation | Responsibility |
| --- | --- |
| FinanceConnector | Fetch news and calendar changes with independent source cursors |
| MessageInbox | Persist messages and their cursor together until the agent acknowledges the page |
| FinanceAgent | Sample BTC, WTI and metals once per attempt, then review the task, notes and messages before writing or notifying |

`collect_connector_step` runs before `run_context_agent_step`. The agent updates notes through scoped tools. It can use `record-skill` and `reminder_skill`. Host configuration binds the recipient.

## Define the task

Specify the source, freshness window, destination and conditions for reminders. For the mail incident, group duplicate timeouts, update the note when duplicate delivery is confirmed and notify only if a release decision is needed. Reuse stable event keys on retries.

## Verify before contributing

Use synthetic inputs for four cases. Check an empty batch, a note-only update, a reminder and a retry after interruption. Inspect files and inboxes without accessing real user data. See the [tests](https://github.com/agentscope-ai/ReMe/blob/main/plugins/finance-watch/tests/test_finance_watch.py) and [installation steps](./index.md).
