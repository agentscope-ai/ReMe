---
title: ReMe 5 — From Memory Infrastructure to a Context Layer
description: Two retry tests used the same message ID. One delivered a single email, the other delivered two. How should an agent revise the project summary without losing either result?
pageClass: blog-post
sidebar: false
---

# ReMe 5 — From Memory Infrastructure to a Context Layer

On Tuesday you send the same email twice with the same message ID. One copy arrives. On Wednesday you restart the mail service between attempts. This time two copies arrive.

A teammate asks during code review.

> Since the message ID takes care of duplicates, can we bump the retry limit from one to three?

An agent has both test reports. What should it change in the project notes to help you answer?

## Both test reports are accurate. The summary needs work. {#finding}

In this fictional incident, a customer received two identical emails on Monday. The server had accepted the request, but the client timed out and retried. The team tested whether reusing a message ID would prevent duplicates. Tuesday’s note read as follows.

> If we retry with the same message ID, the recipient gets one copy.

Changing “one copy” to “two copies” would lose Tuesday’s result. Keep both reports and add the condition that changed.

> **Keep the retry limit at one for now.** On Tuesday the service ran continuously and delivered one copy. On Wednesday we restarted the service between requests and it delivered two copies with the same ID. Before raising the limit, check whether the service remembers previously seen IDs across restarts.

This is the job of the context layer in ReMe 5. Keep the evidence so readers can check what happened, and update the conclusion they need for today’s decision.

## Why keep the original notes? {#evidence}

Did we restart the client or the mail service? That detail changes where an engineer should look.

The Markdown notes in the [quick start](../quick_start.md#notes) describe the situation before testing. The first line of `remefs://project/mailer/tue.md` reads

> The server accepted mail 42 before the client timed out.

This confirms that the server accepted the message before the client timed out. Testing ID reuse is still a to-do. **A plan and a result can contain the same keywords.**

[Search](../memory_search.md) for the note and use [Shell](../shell.md) to read the surrounding lines. For dozens of tests, use [Python CodeAct](../python.md) to count deliveries by message ID. The `file-system` plugin supports all three without a model.

::: details What can an agent read, and where do search results come from?
Python runs in a sandbox. Code accesses files through the built-in `reme` object. ReMe checks the requested operation and path before accessing storage.

![A sandboxed Python call passes through operation and path checks before it reaches storage](../../figure/reme5/files.svg)

Full-text, tag and link indexes offer three ways to find notes. A separate context index tracks summaries in memory directories. These queries work with the file system plugin alone.

![Notes supply the full-text, tag and link indexes. Summaries supply the context index.](../../figure/reme5/index.svg)
:::

## Who revisits the summary? {#update}

Wednesday’s tester may never have read Tuesday’s note. Asking every reviewer to reconstruct the timeline is slow. A **Context Agent** in ReMe 5 can use new evidence to update the shared summary in the background.

![An agent works directly with memory files while a Context Agent uses authorized session records to maintain notes and summaries in the same workspace](../../figure/reme5/layers.svg)

For the mail service, use the `default` preset to [configure a model and session sources](../quick_start_context.md#model), then [bind the working directory to the project](../project_memory.md#bind). Selected conversations may be sent to the model provider. Only grant access to logs you’re comfortable sharing with it.

Once ReMe has collected the completed Codex or Claude Code turn, the project agent can compare it with existing notes. “Try a restart tomorrow” is a plan. “Two copies arrived after the restart” supports a narrower claim, but leaves the cause open.

The wording in `remefs://project/mailer/SUMMARY.md` depends on the model and its [task](../manage_agent.md#task). You can edit the file directly. Adding notes alone does not trigger conversation collection.

::: details Why can the conversation appear before the project summary changes?
The connector tracks how far it has read in the log. Each Context Agent tracks which messages it has processed. The project agent can wait for several turns or a time threshold before reviewing them together. Check [collection](../connector.md) and [project progress](../project_memory.md#verify) separately.

![The connector saves its read position and each Context Agent acknowledges its own batch](../../figure/reme5/pipeline.svg)
:::

## How far should this decision travel? {#scope}

You said “hold off on more retries” while working on email. Should your agent bring that up the next time you’re writing a file downloader?

Three built-in agents can read the same turn and keep different details.

- **Session memory** can preserve the steps to reproduce the problem. Confirm the first request was accepted, restart the mail service, retry and count the copies.
- **Project memory** can preserve the team’s decision. Keep one retry and revisit the limit after the restart test passes.
- **Global memory** can leave your preferences untouched. This incident says little about how you feel about retries in general.

![Session, project and global agents review authorized inputs independently. The working directory determines the project.](../../figure/reme5/scopes.svg)

Once the service has indexed the `mailer` summary, query it from another session.

```bash
reme list_context type=project project_name=mailer
```

[`list_context`](../context.md#list-context) returns indexed summaries without calling a model. Start with the decision in `summary`. If testing just finished, check the latest report in case the summary still reflects Tuesday’s evidence.

::: details How can another agent check the same evidence?
CLI, MCP and HTTP clients can use the same ReMe service. Each caller sees only the records it has permission to read.

![Three clients query the same service for the context each is allowed to read](../../figure/reme5/hub.svg)

`path` points to the directory containing the summary. Use `list_frontmatter` to browse topics there, then open the relevant notes.

![Follow a project summary to its directory and browse the topics for supporting notes](../../figure/reme5/cover.svg)
:::

## When does an update deserve a notification? {#reminder}

A meeting moves from Wednesday to Friday. Three outlets report the change. If you care about the decision, one calendar update is enough. Wait for the official statement before deciding whether to send an alert.

The optional [Auto Finance](../plugins/auto-finance.md) plugin checks calendars, news and prices. Its agent updates notes and can submit a reminder to an inbox when the task calls for it. The client handles desktop or chat delivery.

![A domain agent records a change or queues a reminder. A personal assistant reads it and a client handles delivery.](../../figure/reme5/reminders.svg)

::: details Where can I extend ReMe for my own work?
For conversations from another coding tool, build a [Harness Connector](../plugins/harness_connector.md) to read its logs. To follow external events, give a [domain Context Agent](../plugins/domain_context_agent.md) instructions about what counts as new evidence and when someone should hear about it.

![Harness connectors bring in session logs. Domain plugins connect external events to specialized agents.](../../figure/reme5/plugins.svg)
:::

## One day later {#decision}

On Thursday the team ships a fix and the restart test passes. Can the agent finally raise the retry limit to three?

Read the decision again. The team agreed to **revisit** the limit after the test passed.

> The restart test passed after the fix. The retry limit is still one. Raising it to three is up for review.

Wednesday’s failed test still matters. It tells the next maintainer exactly why the test restarts the service.

[Read the mail notes](../quick_start.md#notes), then [discuss the retry proposal](../quick_start_context.md#chat). After the first session summary appears, [add evidence in the same conversation](../quick_start_context.md#check). Check whether the summary distinguishes a proposal from a decision.
