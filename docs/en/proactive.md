# Proactive monitoring and reminders

A Friday data release moves to next week. Updating the note may be enough if you only track dates. A report due Friday gives the agent a reason to alert you.

## Where does information come from between conversations?

The optional [Auto Finance plugin](./plugins/auto-finance.md) illustrates this pattern. Its [configuration](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) runs two steps in one scheduled job every five minutes by default.

1. The [connector](../../plugins/auto-finance/src/reme_auto_finance/components/connector.py) collects news and calendar events from configured sources and queues messages in the `auto-finance` inbox.
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) also invokes a [market sampler](../../plugins/auto-finance/src/reme_auto_finance/sources/market.py) while preparing inputs. A quiet news cycle still allows sampling. Quotes and messages can enter the same run, with input limits determining individual batches.

The [domain agent](../../reme/plugins/context_agent/components/agent/plugin.py) can maintain summaries and topics under `plugin/auto-finance/`. The base service alone leaves this plugin inactive. See [Domain Context Agent](./plugins/domain_context_agent.md) for custom sources.

## Which changes deserve attention?

Consider this example task. Agent instructions and evidence determine the actual choice.

| Evidence | Long-term memory | Reminder |
| --- | --- | --- |
| First announcement of a Friday release | Record date, source and open questions | A note may suffice unless the user asked for updates |
| Another outlet repeats the date | Verify the source and retain the decision | Avoid a duplicate |
| Official postponement affects Friday’s report | Revise the date and conditions | Explain the change, impact and decision needed |
| Friday’s report is cancelled | Keep the new release date | Check whether to cancel the pending reminder |

Two inboxes participate. `auto-finance` receives evidence for analysis. `remy` receives reminders for a personal assistant. Consuming evidence in the first inbox does not automatically create a reminder in the second.

<a id="dedup"></a>

## Who can submit, cancel and acknowledge?

The [reminder Jobs](../../reme/plugins/context_agent/steps/reminder.py) separate `reminder_outbox` for senders from `reminder_inbox` for recipients. A sender needs a bound recipient and tool access, and must finish reading the batch before adding or cancelling a reminder.

| Action | Sender | Recipient |
| --- | --- | --- |
| `list` | Inspect reminders it sent | Inspect the bound inbox |
| `add` | Submit a reminder | — |
| `cancel` | Cancel its own pending reminder | — |
| `mark_read` | — | Acknowledge processing |

The [inbox](../../reme/plugins/context_agent/components/inbox/reme.py) reuses a pending item from the same sender with identical text. The 24-hour [archive window](../../reme/plugins/context_agent/components/inbox/reminder_archive.py) starts at handling for read items and receipt for cancelled items. The agent checks for reworded duplicates.

For retries, ordered reference IDs identify the batch. Without references the tool uses the current run ID.

## Has the notification reached the user?

A new entry starts as `pending`. The receiving agent can mark it `read` or the original sender can cancel it (`cancelled`). Either outcome [archives the item](../../reme/plugins/context_agent/components/inbox/reminder_archive.py).

On a `default` service, inspect the full response with history to compare each status with its receipts.

```bash
reme reminder_inbox action=list status=all --json
```

Desktop and chat notifications require client integration. Check the channel’s [delivery and user-read receipts](./reminder.md#receipts) independently.
