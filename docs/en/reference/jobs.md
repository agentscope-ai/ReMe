## Look up a command

To read the mail project summary, try these two commands against the running service. The first shows accepted arguments and the second runs the query.

```bash
reme help job=list_context
reme list_context type=project project_name=mailer
```

The same request looks slightly different in each client.

| Client | Call | Arguments |
| --- | --- | --- |
| [CLI](../integration.md) | `reme list_context` | `type=project project_name=mailer` |
| [MCP](../mcp.md) | `reme_list_context` | `{"type":"project","project_name":"mailer"}` |
| [HTTP](../http_api.md) | `POST /list_context` | `{"type":"project","project_name":"mailer"}` |

## Before copying an example {#examples}

Pick the command you need. Use a demo workspace because writes and uploads persist on the service.

| Commands | Preparation |
| --- | --- |
| Read examples such as `shell`, `search` and `python` | Create the [two mail notes](../quick_start.md#notes). Tag and link queries can be empty until you add tags and references |
| `apply_patch` and `update_frontmatter` | [Create the draft](../memory_files.md#draft), apply the patch once, then update the header. Both examples leave the quick start notes alone |
| `upload`, `download` and `view_image` | Upload a local `plan.md` before downloading to a new `copy.md`. `pwd -P` gives the physical directory path. For images, [upload](../integration.md#file-transfers) your own `board.png` to `remefs://project/mailer/board.png` |
| `manage_agent` and `manage_reminder` | Start the [context service](../quick_start_context.md#start). Check status before [binding a project directory](../project_memory.md#bind) or [handling reminders](../reminder.md#review) |

## Read a parameter table

1. **Preset.** `file_system · default` means both presets include the job. A job marked only `default` is absent from the file preset. Your service may [limit jobs](../runtime.md) further.
2. **Required fields.** Listing agents with `manage_agent` needs no task text. Selecting `action=update_task` requires `task`. An action name in the requirement column identifies when the condition applies.
3. **Type.** A project’s `paths` is an array, even for one directory such as `["/work/mailer"]`. Quote the whole array with single quotes in a shell. Send a JSON array over HTTP.

A successful query can return an empty list when no summary exists. Check `success` in the HTTP response or pass `cli_json=true` to the CLI.

The [generator](../../../github-pages/scripts/generate-content.mjs) reads the [file preset](../../../reme/builtin/config/file_system.yaml), [default preset](../../../reme/builtin/config/default.yaml) and [action parameters](../../../reme/steps/context_agent/manage.yaml). Run `reme help` for the commands available on your service.
