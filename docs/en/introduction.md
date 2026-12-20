# What is ReMe?

ReMe gives AI agents a local-first memory file system and a unified context layer. Agents can work directly with project notes or query session progress, project decisions and long-term preferences.

## Two ways to use one workspace

**Work directly with files.** Write a decision, its sources and the next action in Markdown. Search the original lines with Shell or process many notes with Python. The `file_system` preset works without a model or access to session logs.

**Build memory from conversations.** Choose `default` after configuring a model and the log directories you want to share. Context Agents use new turns to maintain session, project and global records. A personal assistant can also check for pending reminders.

## Find project context

After you configure a model, authorize session logs and [map the project directories](./context.md), `auto-project` can update a project overview from matching sessions. For the example project `mailer`, open the path returned in `origin_path` when available. A newly mapped project may have no overview yet.

![Query the project and open the overview at the returned path](../figure/reme5/cover.svg)

## Start with a task

| Goal | Guide | Check the result |
| --- | --- | --- |
| Explore project notes | [Quick start](./quick_start.md) | Find two distinct tasks in three matches |
| Use your existing agent | [Connect an agent](./integration.md) | A new session can locate the repeated task in both notes |
| Work across checkouts | [Configuration](./configuration.md) → [Shared context](./context.md) | Two working directories map to one project |
| Understand access and storage | [Design and architecture](./architecture.md) | Distinguish source records, memory files and derived indexes |
| Extend ReMe | [Build a plugin](./plugins/index.md) | Add a session format or process domain events |

Local-first describes the default storage. When you enable context processing, selected content can go to your configured model provider. For file tools alone, start with `reme start config=file_system`.

[Project README](./overview.md) · [The ReMe 5 story](./blog/reme5.md) · [Troubleshooting](./troubleshooting.md)
