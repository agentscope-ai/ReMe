# What is ReMe?

ReMe is an open-source memory tool that lets AI agents share editable Markdown notes. If you investigated duplicate emails with Codex yesterday, Claude Code can pick up the work today by reading your decision and checking the original evidence.

<a id="get-started-with-reme"></a>
[Install ReMe](./installation.md), then choose a tutorial.

- [Explore memory](./quick_start.md) by investigating two notes, recording a decision and reading it back. No model required.
- [Connect your agent](./quick_start_agent.md) to save a release rule and recall it in another session or client.
- [Explore context](./quick_start_context.md) by adding evidence to a conversation and watching the decision in its summary change.

The first two tutorials share a file service. The third sends selected conversation content to your configured model. Check which logs ReMe may read before you start.

![Agents edit notes in a shared workspace and a Context Agent updates summaries from authorized conversations](../figure/reme-overview-animated.svg)

## Notes, summaries and indexes

A workspace keeps both source evidence and the current decision. Choose a query by what you know about the mail project.

| Starting point | What to read | Question it answers |
| --- | --- | --- |
| A path | Read `project/mailer/tue.md` with `shell` | When did the server accept the email? |
| A word | Use `search` for `accepted` | Which note mentions the time of acceptance? |
| A project | Look up `mailer` with `list_context` | What retry policy did the team choose? |

`list_context` reads a saved `SUMMARY.md`. A newly indexed note can appear in search while the summary list is still empty. [Write the summary and link the evidence](./quick_start.md#summary) or let a [Context Agent](./context_agent.md) update it as new evidence arrives. Looking up saved summaries requires no model.

Collection starts at the end of existing logs on the first run by default. To process older conversations, see [Import session history](./connector.md#history).

If you have a workspace, [find a task](./guide.md). To trace a request, read [Architecture](./architecture.md). For application integration, [choose a development path](./developers.md).
