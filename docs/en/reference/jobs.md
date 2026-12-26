## Look up a command

Check the arguments, then read the mail project summary.

```bash
reme help job=list_context
reme list_context type=project project_name=mailer
```

Pair `project_name` with `type=project`. An empty `project.items` array means the query succeeded but found no readable summaries. See [connection options](../guide.md#choose) for MCP and HTTP.

## Before copying an example {#examples}

Pick the command you need. Use a demo workspace because writes and uploads persist on the service.

| Commands | Preparation |
| --- | --- |
| `shell`, `search`, `python`, `traverse` | Create the [two notes](../quick_start.md#notes), then [link to the evidence](../quick_start.md#summary) |
| `list_tags` | Create the [tagged note](../memory_search.md#tags) |
| `list_context` | Pick the session or project query [for your exercise](../context.md#examples) |
| `apply_patch` and `update_frontmatter` | [Create the draft](../memory_files.md#draft), apply the patch once, then update the header. Both examples leave the quick start notes alone |
| `upload`, `download` and `view_image` | Upload a local `plan.md` before downloading to a new `copy.md`. `pwd -P` gives the physical directory path. For images, [upload](../integration.md#file-transfers) your own `board.png` to `remefs://project/mailer/board.png` |
| `manage_agent` and `manage_reminder` | Start the [context service](../quick_start_context.md#start). Check status before [binding a project directory](../project_memory.md#bind) or [handling reminders](../reminder.md#review) |

Supervised services also load [`restart_service`](../http_api.md#restart). Run `reme help job=restart_service` to inspect the restart arguments on your service.

## Read a parameter table

1. **Preset.** `file_system · default` means both presets include the job. A job marked only `default` is absent from the file preset. Your service may [limit jobs](../runtime.md) further.
2. **Required fields.** Listing agents with `manage_agent` needs no task text. Selecting `action=update_task` requires `task`. An action name in the requirement column identifies when the condition applies.
3. **Type.** A project’s `paths` is an array, even for one directory such as `["/work/mailer"]`. Quote the whole array with single quotes in a shell. Send a JSON array over HTTP.

The [generator](../../../github-pages/scripts/generate-content.mjs) reads the [file preset](../../../reme/builtin/config/file_system.yaml), [default preset](../../../reme/builtin/config/default.yaml) and [action parameters](../../../reme/steps/context_agent/manage.yaml). Run `reme help` for the commands available on your service.
