# Proactive monitoring and reminders

Suppose a release scheduled for Friday moves to next week. A domain agent can revise its calendar note. If the user planned to submit a report based on that release on Friday, the change might also deserve an immediate notification. **Updating facts and requesting someone’s attention are separate actions.**

## Where does information come from between conversations?

The optional [Auto Finance plugin](./plugins/auto-finance.md) illustrates this pattern. Its [configuration](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) runs two steps in one scheduled job every five minutes by default.

1. The [connector](../../plugins/auto-finance/src/reme_auto_finance/connector.py) collects news and calendar events from configured sources and queues messages in the `auto-finance` inbox.
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/agent.py) also invokes a [market sampler](../../plugins/auto-finance/src/reme_auto_finance/market.py) while preparing inputs. A quiet news cycle still allows sampling. Quotes and messages can enter the same run, with input limits determining individual batches.

The [domain agent](../../reme/components/context_agent/plugin.py) can maintain summaries and topics under `plugin/auto-finance/`. The base service alone leaves this plugin inactive. See [Domain Context Agent](./plugins/domain_context_agent.md) for custom sources.

## Which changes deserve attention?

Consider this example task. Agent instructions and evidence determine the actual choice.

| Evidence | Long-term memory | Reminder |
| --- | --- | --- |
| First announcement of a Friday release | Record date, source and open questions | A note may suffice unless the user asked for updates |
| Another outlet repeats the date | Verify the source and retain the decision | Avoid a duplicate |
| Official postponement affects Friday’s report | Revise the date and conditions | Explain the change, impact and decision needed |
| Friday’s report is cancelled | Keep the new release date | Check whether to cancel the pending reminder |

Two inboxes participate. `auto-finance` receives evidence for analysis. `remy` receives reminders for a personal assistant. Consuming evidence in the first inbox does not automatically create a reminder in the second.

## Who can submit, cancel and acknowledge?

The [reminder tool](../../reme/steps/inbox/manage_reminder.py) exposes operations according to the caller’s role. A sender needs a configured recipient and access to `manage_reminder`. It must read all required batch inputs before submitting or cancelling. The built-in `auto-dream` agent also has this capability.

| Action | Sender | Recipient |
| --- | --- | --- |
| `list` | Inspect reminders it sent | Inspect the bound inbox |
| `add` | Submit a reminder | — |
| `cancel` | Cancel its own pending reminder | — |
| `mark_read` | — | Acknowledge processing |

The [inbox](../../reme/components/inbox/reme_inbox.py) checks source and message text. Repeated submissions by the same sender reuse an identical pending reminder. The [reminder tool](../../reme/steps/inbox/manage_reminder.py) identifies a batch by its ordered input reference IDs. With no references it uses the run ID, which changes between runs. Ordinary recent deduplication spans 24 hours, measured from handling for read items and from receipt for cancelled items. Agents still need to compare differently worded messages about the same event.

## Has the notification reached the user?

On a service running `default`, the recipient can inspect pending and historical records without changing them. An empty list can simply mean no reminders exist.

```bash
reme manage_reminder action=list
reme manage_reminder action=list status=all
```

`pending` means the recipient agent has not yet handled the item. Its `mark_read` action sets `read` and records `agent_read_at`. A sender can change only its own pending reminders to `cancelled`. Both terminal states enter the [archive](../../reme/components/inbox/reminder_archive.py).

**Agent acknowledgement, channel delivery and a user read are independent.** Trusted channel adapters record `delivered_at` and `user_read_at`. Late receipts can arrive after archival. Cancellation cannot recall a delivered message. Chat and system notifications require a client integration. See [Reminders](./reminder.md).
