# What is ReMe?

ReMe is open-source memory infrastructure for AI agents. It stores experience in files that people and agents can read and edit. Its **context layer** builds on those files to keep track of current decisions, the conditions they depend on and questions that remain open as new conversations, test results and external events arrive.

A coding assistant can check the reasoning behind a technical decision. A personal assistant can apply your reporting preferences across projects. A domain agent can follow an announcement through to the release of official results. Each can access the same workspace through the CLI, MCP or HTTP, within its permissions.

![Agents edit notes directly and Context Agents maintain summaries from authorized sessions in the same workspace](../figure/reme-overview-animated.svg)

## From memory to a context layer

Imagine you maintain an email service. To reduce missed deliveries, the team wants to increase automatic retries after a timeout from one to three. You ask your coding assistant whether it is safe to make the change.

A search for “retry” turns up three records.

| When | What happened | Why it matters today |
| --- | --- | --- |
| Monday | The client timed out, but email 42 arrived twice. | Check whether the server accepted the first request. |
| Tuesday | Logs showed acceptance before the timeout. A follow-up test sent two requests with the same ID and produced one delivery. | Reusing an ID prevented duplicates while the server stayed up. |
| Wednesday | After a server restart, retrying with the same ID produced a second delivery. | Increasing retries could cause more duplicates across restarts. |

An assistant that finds only Tuesday’s test might recommend more retries. One that finds only Wednesday’s failure might miss the conditions under which deduplication worked.

**Memory helps agents recover what happened. Context helps them decide which facts still apply.** Here the assistant needs a decision that preserves the test conditions and points back to the evidence.

> Keep the retry limit at one for now. Reusing a message ID prevented duplicates within one process, but a restart allowed another delivery. Before increasing the limit, verify that the deduplication records survive a restart.

## Memory infrastructure

ReMe stores memory locally by default. Each note has a path such as `remefs://project/mailer/retry.md`. You can open and edit the Markdown while agents search, compare and analyze the same files.

- **Memory as File** means writing conclusions, conditions and evidence in the Markdown body. Frontmatter holds descriptions and tags. Relative links connect related notes.
- **File as Memory** means existing Markdown can become searchable when you place it in an indexed memory directory. The files retain the original text, and ReMe can rebuild the indexes from them.

![Four indexes derive from Markdown bodies, tags, links and summaries](../figure/reme5/index.svg)

If you only remember “mail timeout,” use [`search`](./memory_search.md) to find relevant passages. If you know where to look, combine `grep`, `sed` and `sort` in the [Linux-style Shell](./shell.md) to check files and line numbers. To group dozens of records by message ID and compare results across restarts, run [Python CodeAct](./python.md) in a sandbox and return just the results you need to the conversation.

The `file_system` preset supports all these operations without a model.

## How context stays current

With automatic processing enabled, **Context Agents** maintain memory in the background. When Wednesday’s result arrives, the agent needs to work out which part of Tuesday’s conclusion still holds.

1. **Collect evidence.** Configure a model and choose the log directories ReMe may read. Connectors save session records from sources such as Codex and Claude Code in the workspace. Each completed turn gives the relevant Context Agents a reference to the corresponding passages.
2. **Check existing memory.** The Context Agent reads the new material alongside existing summaries and topic notes. The server restarted in only one of the two tests, so both results matter.
3. **Revise the conclusion.** The open question about restarts becomes a confirmed duplicate delivery after a restart. Detailed test steps and evidence can go in a separate topic note. If nothing needs updating, the agent can leave memory unchanged.

Other agents can start with `list_context`. The returned `summary` contains the body of `SUMMARY.md`, and `path` points to its directory. To verify a decision, pass the directory to `list_frontmatter` and open the relevant notes.

**Reading an existing summary needs no model call.** Search can find ordinary notes. A [context query](./context.md) returns only valid, nonempty `SUMMARY.md` files in recognized memory directories. Saving two notes together does not trigger session processing.

## Which context applies?

A test result, a team decision and a personal preference have different scopes. Three built-in Context Agents can read the same turn and independently decide what belongs in their respective records.

![A session turn can reach the session, project and global memory agents independently](../figure/reme5/scopes.svg)

| Scope | Maintained by | Example |
| --- | --- | --- |
| Session | `auto_memory` | The restart test is complete. Next, check how the server stores deduplication records. |
| Project | `auto-project` | The mail team will keep the retry limit at one until deduplication works across restarts. |
| Global | `auto-dream` | The user explicitly wants test reports in every project to lead with conclusions, followed by evidence. |
| Domain | A custom Context Agent | A finance plugin tracks a release date, the official figures and later revisions. |

Project memory follows [working directory mappings](./project_memory.md). A request to “lead with the conclusion this time” applies to that task. Before treating an inferred habit as a lasting preference, the default global memory task looks for independent evidence across different situations. See [Memory scopes](./memory.md).

## Monitoring and reminders

Some changes happen outside conversations. An agency might announce a release date on Monday and publish the actual figures on Friday. With the optional [Auto Finance](./plugins/auto-finance.md) plugin, a domain agent can follow both events, update the same note and cite its sources.

Updating memory and sending a reminder are separate decisions. Routine changes can stay in the notes. For an event that meets the alert criteria, an authorized agent can add an item to the [reminder inbox](./reminder.md). A personal assistant can then read it and decide how to notify you.

## Get started with ReMe

[Install ReMe](./installation.md) and pick any guide. Search notes with the CLI, let your coding assistant read and write memory, or have ReMe update summaries as you work.

| Goal | Start command | Model for ReMe | Skill |
| --- | --- | --- | --- |
| [Explore memory](./quick_start.md) | `reme start config=file_system` | No | No |
| [Connect your agent](./quick_start_agent.md) | `reme start config=file_system` | No | Yes, for this guide |
| [Explore context](./quick_start_context.md) | `reme start` | Yes | No |

You can combine these workflows. With automatic updates enabled, your assistant can still use the skill to query the same service. Review the session directories first. Selected content goes to the model you configure.

## Already installed?

| Starting point | Try this |
| --- | --- |
| Notes containing a quote | [Find the note by keyword](./memory_search.md#evidence) and read the surrounding lines. |
| Conversations to catch up on | Check [capture settings](./connector.md#start), then [look up a session](./context.md#recent). |
| A decision spanning two repositories | [Bind both directories to one project](./project_memory.md#bind) so future discussions contribute to the same summary. |

Follow the email example in [Architecture](./architecture.md) to see how these workflows fit together.
