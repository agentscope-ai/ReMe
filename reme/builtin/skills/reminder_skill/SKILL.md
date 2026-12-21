---
name: reminder-skill
description: Decide whether a ReMe task should notify the user, choose a priority, prevent duplicates and cancel obsolete pending reminders.
---

# Decide whether to notify the user

Stay quiet by default. Check the task, the user's original request and the latest evidence. Honor any “only when” condition. Finishing a batch, editing a record or seeing the same evidence again needs no notification.

## 1. Decide whether the change matters now

Would this change what the user decides or does now? If it would not, stay quiet unless the user requested an alert or digest. When uncertain, wait. Avoid interrupting the user to ask if they want a reminder.

| Situation | Action |
| --- | --- |
| A tentative observation, routine maintenance or a known issue with no change | Stay quiet |
| The user requested an immediate alert when this condition occurs, or waiting would miss the opportunity to act | P0, attempt immediate notification subject to delivery settings |
| A material change affects the plan or requires a decision that can wait | P1, show when the user is available |
| The user requested a digest and there is useful new information | P2, include in the scheduled digest |

For example, the user wants to hear about release failures only when a decision is needed. Wait for automatic retries. If three checks still fail and block the release, ask whether to rerun them. If the checks recover first, stay quiet.

## 2. Submit one reminder per change

Use the authorized `reme_manage_reminder` tool. The service selects the recipient. Check your full history with `reme_manage_reminder(action="list")`, including read and cancelled items. Use a stable `dedup_key` based on the event and change. Keep it across retries and wording changes.

Compare the event and its impact with prior notices. A new source, different wording, another session or no reply from the user does not justify repeating it. Combine related updates into one short notice. Follow up only if the impact, deadline or decision changes materially or a user-requested repeat is due. Mention only what changed.

State the result in the title, explain the impact and ask one concrete question if needed. Include only verified `context_refs` the recipient can access. Omit secrets, raw transcripts and unrelated personal details.

```text
reme_manage_reminder(
    action="add",
    dedup_key="reme-run-42-failed",
    message={
        "priority": "P1",
        "title": "Three ReMe release checks failed",
        "content": "Automatic retries are exhausted and the release is paused. Rerun the three failed checks?",
        "context_refs": ["remefs://global/release/OVERVIEW.md"]
    }
)
```

## 3. Check the result

- The returned `notice_id` confirms submission. Only the receiving assistant can mark a reminder read. Channel delivery and the user's read receipt are separate events.
- After a timeout, check history first. Retry with the same key only if the change still matters and no matching entry exists. Never bypass the tool by writing directly to the inbox.
- If the issue clears, check `reme_manage_reminder(action="list", status="pending")`. Cancel only your own matching notice while it is unprocessed and undelivered. Pass the actual returned ID to `reme_manage_reminder(action="cancel", notice_id=notice_id)` and verify the result. If already delivered, apply the user's criteria to any recovery message.
