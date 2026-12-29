# Proactive monitoring and reminders

A Friday data release moves to next week. Updating the note may be enough if you only track dates. A report due Friday gives the agent a reason to alert you.

## Where does information come from between conversations?

The optional [Auto Finance plugin](./plugins/auto-finance.md) illustrates this pattern. Its [configuration](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) runs two steps in one scheduled job every five minutes by default.

1. The [connector](../../plugins/auto-finance/src/reme_auto_finance/components/connector.py) collects news and calendar events from configured sources and queues messages in the `auto-finance` inbox.
2. [FinanceAgent](../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) also invokes a [market sampler](../../plugins/auto-finance/src/reme_auto_finance/sources/market.py) while preparing inputs. A quiet news cycle still allows sampling. Quotes and messages can enter the same run, with input limits determining individual batches.

The [domain agent](../../reme/plugins/context/components/agent/plugin.py) can maintain summaries and topics under `plugin/auto-finance/`. The base service alone leaves this plugin inactive. See [Domain Context Agent](./plugins/domain_context_agent.md) for custom sources.

## Which changes deserve attention?

Consider this example task. Agent instructions and evidence determine the actual choice.

| Evidence | Long-term memory | Reminder |
| --- | --- | --- |
| First announcement of a Friday release | Record date, source and open questions | A note may suffice unless the user asked for updates |
| Another outlet repeats the date | Verify the source and retain the decision | Avoid a duplicate |
| Official postponement affects Friday’s report | Revise the date and conditions | Explain the change, impact and decision needed |
| Friday’s report is cancelled | Keep the new release date | Check whether to cancel the pending reminder |

`auto-finance` and `remy` each own an inbox. The former receives news and market data. The latter receives reminders submitted by background agents. After `auto-finance` acknowledges its input, each submitted reminder stays pending until an external assistant marks it read through `reminder_inbox` or the sender cancels it.

<a id="dedup"></a>

## Check for duplicates and send a reminder

An [authorized sender](./reminder.md#roles) uses [`reminder_outbox`](https://reme.agentscope.io/en/prompts#tool/reminder_outbox). [Adding or cancelling](../../reme/plugins/context/steps/reminder.py) checks the recipient and the active batch.

| Scenario | Arguments |
| --- | --- |
| Check before submitting or after a timeout | `{"action":"list","include_read_hours":24}` |
| Check pending reminders only | `{"action":"list"}` |
| Send a new reminder | `{"action":"add","priority":"P1","content":"Mail service release 42 failed. The previous version is still running. Retry the release?"}` |
| Check the state and receipts by ID | `{"action":"list","notice_id":"NOTICE_ID"}` |
| Withdraw an obsolete reminder when the task permits | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

- **Check for duplicates.** `include_read_hours` accepts 1–24 and returns pending items plus recent reads by `agent_read_at`. Omit `status` and `notice_id`. Compare the event, impact and next step even when the wording differs.
- **Pick a priority.** Follow the task instructions. Use P0 for urgent items, P1 for decisions that can wait and P2 for requested digests.
- **Handle timeouts.** `add` commits immediately. Check the records before retrying missing items verbatim.

### Which duplicates does ReMe catch?

The [inbox](../../reme/plugins/context/components/inbox/reminder.py) matches the sender and exact content. A pending item is always reused. Retries of the same batch also keep the ID. The ordered reference IDs identify the batch, falling back to the current run ID for an empty list.

Across batches, the [archive](../../reme/plugins/context/components/inbox/reminder_archive.py) reuses a record for 24 hours after processing a read item or receiving a cancelled one. The agent still needs to recognize reworded duplicates.

## Merge, replace or withdraw reminders

Suppose both a release and a retry failed on the same database timeout. The user needs to decide only once.

1. Keep an existing item if it covers both failures. Otherwise, submit the combined message first.
2. Verify its `notice_id`, content and status. Cancel superseded pending items one at a time only after confirming the retained item is complete and `pending` or `read`. Check the list after a timeout.
3. Cancel resolved items directly. If a delivered message could mislead the user, send a correction. Recipients can relay a single update and mark each handled ID read separately.

## Verify the final state

Inspect the recipient’s full response on a `default` service.

```bash
reme reminder_inbox action=list status=all --json
```

A `pending` reminder awaits action. Both `read` and `cancelled` are final. Check the channel’s [delivery and user-read receipts](./reminder.md#receipts) independently.
