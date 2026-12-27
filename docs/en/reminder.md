# Reminders

A release failed and you need to decide whether to retry. A background agent can put the decision in your inbox. Desktop or chat alerts require a client connected to a notification channel.

## Check for pending decisions {#review}

[Start the context service](./quick_start_context.md#start), then check pending items in terminal two. Listing preserves their status and sorts by priority, oldest first within each priority.

```bash
reme reminder_inbox action=list
```

`[]` means nothing is pending. Read `content` and note the `notice_id`. **Mark the item read after handling it.** Replace `NOTICE_ID` with its ID.

```bash
reme reminder_inbox action=mark_read notice_id=NOTICE_ID
reme reminder_inbox action=list notice_id=NOTICE_ID
```

The second command should show `status=read`. The item leaves the default list. After a timeout, check its ID before retrying. To browse history, filter by status.

```bash
reme reminder_inbox action=list status=read
reme reminder_inbox action=list status=cancelled
reme reminder_inbox action=list status=all
```

## Who can send reminders? {#roles}

| Role | Allowed actions |
| --- | --- |
| CLI, HTTP or public MCP tools | List and mark read as recipient. No manual submission or cancellation |
| Authorized background agent | List its own records, submit reminders and cancel its own pending items |
| Notification channel | Deliver messages and report delivery and user reads when available |

In the [default preset](../../reme/builtin/config/default.yaml), only `auto-dream` can send reminders, addressed to `remy`. [Plugins](./plugins/auto-finance.md) can configure other senders. A sender must finish reading the required batch inputs before submitting or cancelling.

<a id="receipts"></a>

## Check delivery

`status=read` confirms that the receiving agent handled the item. Check the three [inbox receipts](../../reme/plugins/context_agent/components/inbox/reme.py) separately.

| Receipt | Meaning | Recorded by |
| --- | --- | --- |
| `agent_read_at` | The receiving agent read the reminder. Status changes to `read`. | Recipient calling `mark_read` |
| `delivered_at` | The notification arrived. | Trusted channel adapter |
| `user_read_at` | The user read the notification. | Trusted channel adapter |

If `delivered_at` is empty, check the client integration and channel support for receipts. The original sender can cancel a `pending` item even after delivery. Cancellation preserves past and future receipts and cannot recall a notification.

![Important changes reach the personal assistant inbox](../figure/reme5/reminders.svg)

## Check for duplicates and send a reminder

These arguments are for the sender’s `reminder_outbox` tool.

| Scenario | Arguments |
| --- | --- |
| Check before submitting or after a timeout | `{"action":"list","include_read_hours":24}` |
| Check pending reminders only | `{"action":"list"}` |
| Send a new reminder | `{"action":"add","priority":"P1","content":"Mail service release 42 failed. The previous version is still running. Retry the release?"}` |
| Check the state and receipts by ID | `{"action":"list","notice_id":"NOTICE_ID"}` |
| Withdraw an obsolete reminder when the task permits | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

- **Check for duplicates.** `include_read_hours` accepts 1–24 and returns pending items plus recent reads by `agent_read_at`. Omit `status` and `notice_id`. Compare the event, impact and next step even when the wording differs.
- **Pick a priority.** Follow the task instructions. Use P0 for urgent items, P1 for decisions that can wait and P2 for requested digests.
- **Handle timeouts.** `add` commits immediately. Check the records before retrying missing items verbatim. See [duplicate handling and cancellation](./proactive.md#dedup).

## Merge, replace or withdraw reminders

Suppose both a release and a retry failed on the same database timeout. The user needs to decide only once.

1. Keep an existing item if it covers both failures. Otherwise, submit the combined message first.
2. Verify its `notice_id`, content and status. Cancel superseded pending items one at a time only after confirming the retained item is complete and `pending` or `read`. Check the list after a timeout.
3. Cancel resolved items directly. If a delivered message could mislead the user, send a correction. Recipients can relay a single update and mark each handled ID read separately.

## Where reminders are stored

Pending items default to `remefs://agents/remy/inbox.json`. Read and cancelled items move to the adjacent [`archive/`](../../reme/plugins/context_agent/components/inbox/reminder_archive.py). ReMe can rebuild `recent.json` from the archive. Prefer a `notice_id` lookup to loading all history.

If the empty inbox is missing, adding a reminder still preserves recent reads from the archive. A retry in the same batch keeps its ID. Across batches, the same sender and text reuse a read reminder for 24 hours after processing, or a cancelled one for 24 hours after receipt, even across archive pages.

## When does a change merit a reminder?

Keep repeated timeout logs in notes. If duplicate delivery jeopardizes a release and someone must decide whether to pause it, [send a reminder](https://reme.agentscope.io/en/prompts#tool/reminder_outbox) with the impact and next step.

## Troubleshooting

- **Summary without a reminder.** Check [which agent handled the input](./manage_agent.md#status). It may lack permission or see no reason to interrupt you.
- **Action denied.** Check the [caller’s role](../../reme/plugins/context_agent/steps/reminder.py) and workspace permissions. Read and cancelled are terminal states.
- **Interrupted archive.** Look up the ID and retry the same action. If space is tight, handle pending items first.
