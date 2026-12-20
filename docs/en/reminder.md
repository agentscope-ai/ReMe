# Reminders

With `default`, authorized agents can send important changes to a central reminder inbox. [Finance Watch](./plugins/finance-watch.md) can attach evidence for a personal agent to review.

```bash
reme manage_reminder action=list status=pending
```

After handling a reminder, run `reme manage_reminder action=mark_read notice_id=ACTUAL_ID` with its returned ID. This records that the receiving agent read it. Delivery and user receipts belong to the consuming client.

Sending requires an identified agent, a deduplication key and a message. Reuse the key when retrying the same event from the same source. Only the sender can withdraw its reminder. Desktop or chat notifications require a connected client.

![Important changes reach the personal assistant inbox](../figure/reme5/reminders.svg)

## When does a change merit a reminder?

Another copy of the same timeout log can stay in the evidence file. A verified duplicate delivery that puts a release at risk may need a human decision. Use a stable `dedup_key` per event. State the impact and decision, and include only evidence the recipient can access in `context_refs`. See [reminder_skill](./reference/skills.md).
