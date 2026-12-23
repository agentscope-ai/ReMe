---
title: ReMe 5 — From Memory Infrastructure to a Context Layer
description: Two retry tests used the same message ID. One delivered a single email, the other delivered two. How should an agent revise the project summary without losing either result?
pageClass: blog-post
sidebar: false
---

# ReMe 5 — From Memory Infrastructure to a Context Layer

[ReMe Blog](./index.md) · [简体中文](https://reme.agentscope.io/zh/blog/reme5)

On Tuesday you send the same email twice, using the same message ID. One copy arrives.

On Wednesday you repeat the test. Two copies arrive.

You changed just one thing. On Wednesday you restarted the mail service between requests.

A teammate asks a question in code review.

> Since the message ID takes care of duplicates, can we bump the retry limit from one to three?

An AI agent that remembers Tuesday’s test might say yes. Now it remembers Wednesday’s test too. **Which sentence in the project notes would you want it to rewrite?**

## Both test reports are accurate. The summary needs work.

This is the fictional mail incident from the ReMe guides. On Monday a customer received the same email twice. The logs showed that the server had accepted the first request. The client timed out waiting for a response and sent the message again. That prompted the two tests.

By the end of Tuesday, someone had written this in the project notes.

> If we retry with the same message ID, the recipient gets one copy.

On Wednesday, changing “one copy” to “two copies” would be just as misleading. The next engineer to run the test in a single process could easily get one.

I’d keep both test reports intact and revise one paragraph in the project summary.

> **Keep the retry limit at one for now.** On Tuesday the service ran continuously and delivered one copy. On Wednesday we restarted the service between requests and it delivered two copies with the same ID. Before raising the limit, check whether the service remembers previously seen IDs across restarts.

The most useful words here are “the service ran continuously.” They add a condition that nobody thought to mention on Tuesday.

That’s the motivation behind ReMe 5’s move **from memory infrastructure to a context layer**. Memory lets an agent look up what happened in each test. A context layer helps it keep the reasoning behind today’s decision up to date as evidence comes in.

## Why keep the original notes?

Someone will eventually ask, “Wait, did we restart the client or the mail service?” Getting that detail wrong could send an engineer looking for a bug in the wrong codebase. Both you and your agent need a way to check.

ReMe stores memory in Markdown files, each with its own path. The two notes in the [memory quickstart](../quick_start.md#notes) take us right up to the first test. Open `remefs://project/mailer/tue.md` and read the first line.

> The server accepted mail 42 before the client timed out.

That tells us when the server accepted the message. A few lines down, testing a retry with the same ID is still on the to-do list. **A plan to run a test and a report that it passed can contain exactly the same keywords.**

That’s why file operations are part of ReMe’s memory infrastructure. If you remember a few words, [search the notes](../memory_search.md). If you know the file, use the [Linux-style Shell](../shell.md) to read the lines around a match. Once you’ve run dozens of tests, an agent can use [Python CodeAct](../python.md) to group deliveries by message ID and count the copies in each group.

The `file_system` preset supports all of this without a model key. You and an authorized agent can edit the notes directly. ReMe can rebuild the search indexes from the files.

::: details What can an agent read, and where do search results come from?
Python runs in a sandbox. Code accesses files through the built-in `reme` object. ReMe checks the requested operation and path before accessing storage.

![A sandboxed Python call passes through operation and path checks before it reaches storage](../../figure/reme5/files.svg)

Full-text, tag and link indexes offer three ways to find notes. A separate context index tracks summaries in memory directories. Both presets support these queries.

![Notes supply the full-text, tag and link indexes. Summaries supply the context index.](../../figure/reme5/index.svg)
:::

## Who revisits the summary?

Even with great search, a summary can go stale. The engineer who restarted the service on Wednesday may have no idea that someone wrote “the recipient gets one copy” on Tuesday.

We could wait until someone asks about retries and have the agent read through several days of notes. Then the reviewer asks, the implementer asks and the tester asks. Each time, an agent has to piece together the same sequence of events.

ReMe 5 moves that work earlier. As new evidence comes in, a **Context Agent** can check the original records in the background and revise a project summary that authorized agents can consult. It shares a workspace with your coding agent.

![An agent works directly with memory files while a Context Agent uses authorized session records to maintain notes and summaries in the same workspace](../../figure/reme5/layers.svg)

For the mail service, use the `default` preset to [configure a model and session sources](../quick_start_context.md#model), then [bind the working directory to the project](../project_memory.md#bind). Selected conversations may be sent to the model provider. Only grant access to logs you’re comfortable sharing with it.

After you discuss the restart test in Codex or Claude Code, ReMe collects the completed turn. When the project’s Context Agent processes it, it reads the original conversation and checks the existing summary and relevant notes.

“We should try a restart tomorrow” belongs on the to-do list. “Two copies arrived after the restart” gives the agent grounds to narrow Tuesday’s claim. An engineer may still need to read the code to find out why. **The test reproduced the failure. Its cause is still an open question.**

The revised paragraph above is an example of what we’d want to see in `project/mailer/SUMMARY.md`. The actual wording depends on the model and its [task instructions](../manage_agent.md#task). You can inspect and edit the file yourself. Simply saving two Markdown notes won’t trigger session collection.

::: details Why can the conversation appear before the project summary changes?
The connector tracks how far it has read in the log. Each Context Agent tracks which messages it has processed. The project agent can wait for several turns or a time threshold before reviewing them together. Check [collection](../connector.md) and [project progress](../project_memory.md#verify) separately.

![The connector saves its read position and each Context Agent acknowledges its own batch](../../figure/reme5/pipeline.svg)
:::

## How far should this decision travel?

You said “hold off on more retries” while working on email. Should your agent bring that up the next time you’re writing a file downloader?

Where a conclusion lives matters as much as how it’s worded. Three built-in Context Agents can read the same turn and decide independently what to keep.

- **Session memory** can preserve the steps to reproduce the problem. Confirm the first request was accepted, restart the mail service, retry and count the copies.
- **Project memory** can preserve the team’s decision. Keep one retry and revisit the limit after the restart test passes.
- **Global memory** can leave your preferences untouched. This incident says little about how you feel about retries in general.

![Session, project and global agents review authorized inputs independently. The working directory determines the project.](../../figure/reme5/scopes.svg)

At the next review, your agent can start with the existing project summary. If the service is running and the `mailer` summary has been written and indexed, this command retrieves it.

```bash
reme list_context type=project project_name=mailer
```

[`list_context`](../context.md#list-context) reads stored summaries without calling a model. A reviewer can read the decision in `summary`. The engineer working on the fix can follow `path` to the directory and look up the test details.

There’s a trade-off. Just after Wednesday’s test, the project summary might still reflect Tuesday’s results. If you have to decide right away, check the latest test report.

::: details How can another agent check the same evidence?
CLI, MCP and HTTP clients can use the same ReMe service. Each caller sees only the records it has permission to read.

![Three clients query the same service for the context each is allowed to read](../../figure/reme5/hub.svg)

`path` points to the directory containing the summary. Use `list_frontmatter` to browse topics there, then open the relevant notes.

![Follow a project summary to its directory and browse the topics for supporting notes](../../figure/reme5/cover.svg)
:::

## When does an update deserve a notification?

Imagine you’re following a meeting scheduled for Wednesday. Today the organizer moves it to Friday. Three news outlets pick up the story that afternoon.

What should your assistant do?

If you’re following the decision expected at the meeting, one date change in your notes is enough. The three reports add nothing about the outcome. On Friday, an official statement announces a decision that affects your work. That’s when a heads-up would help.

The [Auto Finance](../plugins/auto-finance.md) plugin illustrates this distinction. It can check calendars, news and prices on a schedule. A domain Context Agent compares incoming information with existing notes and decides whether to revise a date, record an outcome or queue a reminder for a personal assistant. A connected client handles desktop or chat notifications.

![A domain agent records a change or queues a reminder. A personal assistant reads it and a client handles delivery.](../../figure/reme5/reminders.svg)

In the mail project, the distinction was between a planned test and a completed one. For the meeting, it’s between an announcement of a future event and the outcome. People who know the domain can write those distinctions into the agent’s instructions.

::: details Where can I extend ReMe for my own work?
For conversations from another coding tool, build a [Harness Connector](../plugins/harness_connector.md) to read its logs. To follow external events, give a [domain Context Agent](../plugins/domain_context_agent.md) instructions about what counts as new evidence and when someone should hear about it.

![Harness connectors bring in session logs. Domain plugins connect external events to specialized agents.](../../figure/reme5/plugins.svg)
:::

## One day later

On Thursday the team ships a fix and the restart test passes. Can the agent finally raise the retry limit to three?

Read the decision again. The team agreed to **revisit** the limit after the test passed.

A useful project summary might now be just three sentences.

> The restart test passed after the fix. The retry limit is still one. Raising it to three is up for review.

Wednesday’s failed test still matters. It tells the next maintainer exactly why the test restarts the service.

To try this yourself, [check the original notes](../quick_start.md), then [discuss the retry proposal with your agent](../quick_start_context.md#chat). Once the first summary appears, [add evidence in the same conversation](../quick_start_context.md#check). Read the second summary and ask two questions. What changed? What stayed true?
