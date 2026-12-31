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

In the [default preset](../../reme/builtin/config/default.yaml), only `auto_dream` can send reminders, addressed to `remy`. [Plugins](./plugins/auto-finance.md) can configure other senders. ReMe checks tool access, the recipient and batch validity when a sender submits or cancels a reminder.

[Remy](../../reme/plugins/context/components/agent/remy.py) owns its reminder inbox. Senders select it with `refs.personal: remy`. External assistants use `reminder_inbox` to read and acknowledge reminders. Remy runs without a model, chat or push delivery.

<a id="receipts"></a>

## Check delivery

`status=read` confirms that the receiving agent handled the item. Check the three [inbox receipts](../../reme/plugins/context/components/inbox/reminder.py) separately.

| Receipt | Meaning | Recorded by |
| --- | --- | --- |
| `agent_read_at` | The receiving agent read the reminder. Status changes to `read`. | Recipient calling `mark_read` |
| `delivered_at` | The notification arrived. | Trusted channel adapter |
| `user_read_at` | The user read the notification. | Trusted channel adapter |

If `delivered_at` is empty, check the client integration and channel support for receipts. The original sender can cancel a `pending` item even after delivery. Cancellation preserves past and future receipts and cannot recall a notification.

![Important changes reach the personal assistant inbox](../figure/reme5/reminders.svg)

Senders use `reminder_outbox` in an active batch. See [sender operations](./proactive.md#dedup) for duplicate checks, retries and cancellations.

## Where reminders are stored

Pending items default to `remefs://agents/remy/inbox.json`. Read and cancelled items move to the adjacent [`archive/`](../../reme/plugins/context/components/inbox/reminder_archive.py). ReMe can rebuild `recent.json` from the archive. Prefer a `notice_id` lookup to loading all history.

## Troubleshooting

- **Summary without a reminder.** Check [which agent handled the input](./manage_agent.md#status). It may lack permission or see no reason to interrupt you.
- **Action denied.** Check the [caller’s role](../../reme/plugins/context/steps/reminder.py) and workspace permissions. Read and cancelled are terminal states.
- **Interrupted archive.** Look up the ID and retry the same action. If space is tight, handle pending items first.
