# What is ReMe?

ReMe is an open-source memory tool that lets AI agents share editable Markdown notes. If you investigated duplicate emails with Codex yesterday, Claude Code can pick up the work today by reading your decision and checking the original evidence.

<a id="get-started-with-reme"></a>
[Install ReMe](./installation.md), then choose a tutorial.

- [Explore memory](./quick_start.md) by investigating two notes, recording a decision and reading it back. No model required.
- [Connect your agent](./quick_start_agent.md) to save a release rule and recall it in another session or client.
- [Explore context](./quick_start_context.md) by adding evidence to a conversation and watching the decision in its summary change.

The first two tutorials share a file service. The third sends selected conversation content to your configured model. Check which logs ReMe may read before you start.

![Agents edit notes in a shared workspace and a Context Agent updates summaries from authorized conversations](../figure/reme-overview-animated.svg)

## From memory to a context layer

**Memory helps you recover what happened. Context helps you decide which conclusions still apply.**

Imagine your email client times out waiting for the server. The team wants to raise the retry limit from one to three to reduce missed deliveries. Your assistant finds two notes.

| Note | Confirmed observation | Open question |
| --- | --- | --- |
| Monday, `mon.md` | The client timed out, but email 42 arrived twice. | Did the first request succeed? |
| Tuesday, `tue.md` | The server accepted the email before the client timed out. | Would the server deduplicate a retry with the same message ID? |

Neither note reports a deduplication test. The next agent needs to know the current decision and why it stands.

> Keep one retry for now. The server may have accepted the email before the timeout. Test whether reusing the message ID prevents duplicate deliveries.

In [Explore memory](./quick_start.md#summary), you save that decision in `SUMMARY.md` with a link to Tuesday’s note. Another agent can use `list_context` to read the decision and follow the link to check the original. You can edit both notes and summaries directly. Looking up an existing summary requires no model.

## What changes when new evidence arrives?

Suppose Wednesday’s test shows that reusing the ID prevents duplicates while the server stays up, yet a second email arrives after a restart. Now the next question is **whether deduplication records survive a restart**. You can edit the summary yourself or let a [Context Agent](./context_agent.md) update it from new conversations you authorize.

On its first run, the full service starts at the end of existing logs by default. To process earlier conversations, see [Import session history](./connector.md#history).

For more detail, see [Architecture](./architecture.md), [Memory scopes](./memory.md) and [Proactive monitoring](./proactive.md). To work with existing notes, [find a guide](./guide.md).
