---
title: ReMe — From a Memory File System to a Personal Context Hub
description: Follow a duplicate email from a pair of notes to a project decision another agent can check.
sidebar: false
---

# ReMe — From a Memory File System to a Personal Context Hub

[ReMe Blog](./index.md) · [简体中文](/zh/blog/reme5)

![Two sessions connected by a handoff with sources](../../figure/reme5/cover.svg)

On Monday a customer receives the same email twice. The client log shows a single timeout.

On Tuesday you and Codex discover the other half of the story. The mail server accepted the message before the client timed out. The client never saw the confirmation and sent it again. You agree to write a test that submits the same message ID twice and counts deliveries.

On Wednesday you open Claude Code with a simple request.

> Can you fix the occasional timeout in the mail client?

It reads the error handling code and suggests adding two more retries.

That’s a reasonable suggestion given what it can see. The test doesn’t exist yet. Tuesday’s discussion never made it into a commit. **The most important progress was a change you decided to hold off on.** Where should a new session look for that decision?

We’ll use a fictional incident to explore the two layers of ReMe. You can reproduce the file operations locally. The engineering decisions are illustrative.

## 01　What should the next agent inherit?

A note saying “fix mail timeouts” sends the next engineer back to square one. A transcript of three days of conversation leaves them searching for a single decisive line.

A useful handoff answers three questions.

- **What happened?** The server accepted message 42 before the client timed out.
- **What decision did that change?** Hold off on extra retries. They could cause duplicate delivery.
- **What remains unverified?** Does submitting the same message ID twice produce just one delivery?

ReMe gives this handoff a stable address. Agents can edit it directly or delegate ongoing maintenance to a Context Agent.

![Agents and Context Agents share a file workspace](../../figure/reme5/layers.svg)

## 02　Use tools agents already know

Give a coding agent two notes and it can inspect the originals, then write a short program to merge repeated tasks. ReMe provides a workspace with explicit access boundaries for those operations.

After [writing the sample notes](../quick_start.md#notes), run this command.

```bash
reme shell cmd="grep -n TODO remefs://project/*.md"
```

```text
remefs://project/mon.md:2:TODO trace message 42
remefs://project/tue.md:2:TODO trace message 42
remefs://project/tue.md:3:TODO test retry with the same message ID
```

A plain set would lose a useful clue. Someone brought up message 42 on two consecutive days. Keep both references when merging the tasks.

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
print(len(tasks))
PY
reme shell cmd="cat remefs://project/handoff.md"
```

The script prints `2`. The first line of the handoff points back to both notes.

```text
TODO trace message 42 (remefs://project/mon.md#2, remefs://project/tue.md#2)
```

The script adds `#2` to mark line two. Recheck the line after edits. With `create_only=True`, a rerun can’t overwrite a colleague’s additions.

![Shell and sandboxed Python share the same authorized paths](../../figure/reme5/files.svg)

Each Shell invocation starts at the workspace root. A Rust engine runs supported commands. Python runs in WASI and accesses files through the preloaded `reme` object. The application chooses a storage backend such as local files or SQLite. The `file_system` preset needs no model credentials.

## 03　Work back from a search hit

Weeks later, you might remember only the timeout. Running `reme search query="timeout" limit=5` finds Monday’s note. Tuesday’s author wrote “timed out” instead. A keyword search can miss half the story.

Follow that second reference from the handoff.

```bash
reme shell cmd="cat remefs://project/tue.md"
```

The first line reads “The server accepted mail 42 before the client timed out.” That changes where to investigate.

![Keywords, tags and links offer three routes back to the source](../../figure/reme5/index.svg)

BM25 ranks matches, tags collect notes by topic, and the graph follows links between files. ReMe can rebuild those indexes from the files. The evidence in the notes determines whether a conclusion still holds.

## 04　Who writes the handoff after you close the window?

Python can merge identical lines. Working out which theory was disproved in twenty turns of conversation takes more context.

The `default` preset adds a second path.

![Connectors collect new events, inboxes hold batches and agents update memory](../../figure/reme5/pipeline.svg)

Consider a completed Codex turn. A connector reads new records and saves its progress. An inbox gives the relevant Context Agent a batch. The agent reads authorized sources and existing notes, then acknowledges the batch after successful processing.

Its task and Skills guide what it keeps. The `record-skill` helps decide what merits a note. The `index-skill` guides tagging and linking. A single `OVERVIEW.md` may be enough for the conclusion and the open question.

[Choose log directories and a model](../configuration.md) before enabling collection. Selected content may go to your model provider. Stay with `file_system` if you prefer to manage notes yourself.

## 05　How far should a decision travel?

![Session, project and global agents consider different scopes](../../figure/reme5/scopes.svg)

Three agents can ask different questions about the same incident.

| Scope | What belongs here? |
| --- | --- |
| Session · auto_memory | The event sequence for message 42, the logs examined and the test still to run |
| Project · project_context_agent | Hold off on more retries until this mail service passes a deduplication test |
| Global · dream_global | One incident gives us no basis for assuming the user opposes retries everywhere |

The agents process their own inputs. Project membership depends on working directory bindings. Sometimes the best global update is to leave a preference unwritten.

## 06　Hand the work to another session

A new session on the same service can inspect the context it has permission to read.

```bash
reme list_projects
reme list_context type=project project_name=mailer
reme list_context type=session
```

This assumes you have [bound the mailer project](../context.md) and processed a session. The notes we wrote by hand won’t turn into session logs.

![Different clients can query one shared context](../../figure/reme5/hub.svg)

With Tuesday’s evidence, Wednesday’s investigation can start with a more precise question.

> Can we submit the same ID twice, simulate a lost response after enqueueing, and count the deliveries?

Terminal agents can use the [Skill and CLI](../integration.md). Tool clients can connect over MCP. A personal agent that follows several projects can also check for pending reminders.

## 07　When is a change worth interrupting someone for?

New information can often wait in a note. A change that affects a decision someone needs to make now might merit a reminder.

[Finance Watch](../plugins/finance-watch.md) periodically reads financial headlines and a snapshot of the current daily BTC candle. Its task guides when to write a note or send a reminder. The sender identifies the event with a stable deduplication key. The recipient can check `reme manage_reminder action=list status=pending`.

![The agent can save a note or leave a reminder for a client](../../figure/reme5/reminders.svg)

A pending reminder, a client delivery receipt and a user read receipt represent different events. A connected client provides desktop or chat notifications.

## 08　Two ways to contribute

If your coding assistant uses another log format, contribute a [Harness Connector](../plugins/harness_connector.md). Append a turn, restart the process and check that the new turn appears exactly once.

If you know a domain, build a [Domain Context Agent](../plugins/domain_context_agent.md). Decide what counts as new evidence, which conclusions to revisit and when to interrupt a user.

![Contribute a session source or domain-specific processing](../../figure/reme5/plugins.svg)

## 09　Leave a record that can change

Suppose Thursday’s test confirms that the server now deduplicates by message ID. Tuesday’s instruction to hold off on retries needs revisiting. Keep the evidence, record the test result and update the next step.

That’s why a handoff needs a source and a place to edit it. The next agent should know both why you stopped and what would let you move forward.

[Try the example](../quick_start.md) · [Configure collection](../configuration.md) · [Contribute](../contributing.md)
