# Reminders

With `default`, authorized agents can send important changes to a central reminder inbox. [Auto Finance](./plugins/auto-finance.md) can cite sources in a reminder for a personal agent to review.

## Review incoming reminders

The CLI and public MCP tool act as the recipient. Omitting `action` defaults to `list` and shows pending reminders in priority order, oldest first within each priority. Queries leave reminders unchanged. Use `status=all` only when you need the full history.

```bash
reme manage_reminder action=list
reme manage_reminder action=list status=read
reme manage_reminder action=list status=cancelled
reme manage_reminder action=list status=all
reme manage_reminder action=list notice_id=NOTICE_ID
```

Replace `NOTICE_ID` with a returned `notice_id`. An ID lookup covers all states and returns at most one record. Add `status` to narrow it further. No match returns `[]`. After handling, merging or deliberately skipping a reminder, run `reme manage_reminder action=mark_read notice_id=NOTICE_ID`. Leave unresolved items pending for a retry.

## Check for duplicates and send a reminder

Only authorized agents with a bound recipient can send and cancel reminders. Senders see only their own records. The examples below show arguments for `reme_manage_reminder`.

| Scenario | Arguments |
| --- | --- |
| Check before submitting or after a timeout | `{"action":"list","include_read_hours":24}` |
| Check pending reminders only | `{"action":"list"}` |
| Send a new reminder | `{"action":"add","priority":"P1","content":"Mail service release 42 failed. The previous version is still running. Retry the release?"}` |
| Check the state and receipts by ID | `{"action":"list","notice_id":"NOTICE_ID"}` |
| Withdraw an obsolete reminder when the task permits | `{"action":"cancel","notice_id":"NOTICE_ID"}` |

1. **Check once per batch.** When a change merits an alert, use `include_read_hours` to include all pending reminders plus those handled in the last 1 to 24 hours, measured from `agent_read_at`. This excludes cancelled reminders. Omit `status` and `notice_id`.
2. **Compare the facts.** Check the subject, event, impact and next step against the results and anything sent in this batch. Skip reworded or syndicated reports. The window only affects the query. Pending reminders never expire automatically. For a material change, a new occurrence or a requested digest, state what changed or specify the new reporting period.
3. **Choose a priority.** Follow any priority given by the task. Use P0 for explicitly requested instant alerts or when delay could cause harm. Use P1 for important decisions that can wait until the user is available. Use P2 for a requested digest and group related changes.
4. **Submit once.** `add` submits immediately. Write `content` as a complete message with the outcome, impact and next step. After a timeout, check recent records. Retry unchanged only if the reminder is missing and still relevant.

For the same sender and text, ReMe returns the existing pending reminder or the one handled within the last 24 hours, even if the priority changes. Replaying the same input batch with identical text also returns the original record, leaving any cancellation intact. The agent checks for differently worded reports of the same event.

## Merge, replace or withdraw reminders

Only the original sender can withdraw a `pending` reminder. Follow any cancellation rules in the task. Both `read` and `cancelled` are final. Retrying the same successful action returns the existing record.

Suppose release 42 and its automatic retry each generated a pending alert. A database timeout explains both failures. If the user has one decision to make, consolidate the alerts.

1. **Check existing messages.** Keep one if it already covers everything. Otherwise submit a combined update first `{"action":"add","priority":"P1","content":"Mail release 42 and its retry failed because the database connection timed out. The previous version is still running. Retry after the connection recovers?"}`.
2. **Confirm which reminder to keep.** Check the returned `notice_id`, content and status. Keep the originals on failure, timeout or a `cancelled` result. Continue only when the replacement covers the old items and is `pending` or `read`.
3. **Withdraw each superseded item.** Call `{"action":"cancel","notice_id":"OLD_ID"}` for each old ID, skipping the ID you kept. If the recipient has already handled an item, leave it in the history. After an interruption, check pending items again before continuing to avoid a duplicate submission.

If the issue has been resolved and no action remains, cancellation alone may suffice. It cannot recall a delivered notification. Send a brief correction if the previous message could mislead the user.

Recipients can also combine related updates into one notification and mark each covered ID read individually. Leave unresolved items pending.

## Check delivery

`pending` means the receiving agent has yet to handle the item. The sender can still withdraw it after delivery or a user read. ReMe keeps existing and late channel receipts. The status stays `cancelled` and the reminder stays out of the pending list.

| Receipt | Meaning | Recorded by |
| --- | --- | --- |
| `agent_read_at` | The receiving agent read the reminder. Status changes to `read`. | Recipient calling `mark_read` |
| `delivered_at` | The notification arrived. | Trusted channel adapter |
| `user_read_at` | The user read the notification. | Trusted channel adapter |

For example, `status=read` with an empty `delivered_at` confirms only that the agent read the reminder. Desktop or chat notifications require a connected client. The [reminder inbox](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/inbox/reme_inbox.py) stores all three receipts independently.

![Important changes reach the personal assistant inbox](../figure/reme5/reminders.svg)

## Where reminders are stored

The default recipient keeps pending reminders in `remefs://agents/remy/inbox.json`. After `mark_read` or `cancel`, ReMe moves the reminder into the adjacent `archive/` directory. JSONL files group reminders by ID. Later delivery and user read receipts are appended to the same group. Pending queries skip the archive even after a restart.

`recent.json` caches recently handled reminder IDs, senders and handling times. Recent queries use the index to load matching records. If it is missing or stale, the archive supplies the records. Prefer `notice_id` for a single reminder. Full history queries remain subject to file system read limits.

After an interrupted archive write, queries only read existing records. Retry `mark_read` or `cancel` on the same reminder to finish archiving it. Other reminders can proceed independently. New submissions reserve space for receipts within the file size, read and write limits. If capacity runs out, handle existing reminders and retry with the same text.

## When does a change merit a reminder?

Another copy of the same timeout log can stay in the evidence file. A verified duplicate delivery that puts a release at risk may need a human decision. If evidence helps, include a path the recipient can access in the message. See [`manage_reminder`](./prompts.md#tool/manage_reminder).
