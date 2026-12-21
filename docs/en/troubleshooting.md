# Troubleshooting

Start with the service that actually received the request. Then check whether the missing item is a file, a search result, a session overview or a reminder. Each has a different source.

## Can the client reach ReMe?

```bash
reme find_reme
reme health_check
reme help
```

Expect `healthy` and the commands exposed to this caller. For a custom port, pass the same `port=2444` to each service call. Check that the client has the matching `REME_API_TOKEN` if authentication is enabled. Only one process can own a workspace. Stop the previous service before restarting with a different preset.

If `list_context` is missing, check the [preset](./configuration.md). It is available with `default`. A service job allowlist can restrict it further.

## I can read a file but cannot find it

Use the demo note to compare a direct read, a text match and a ranked search.

```bash
reme shell cmd="cat remefs://project/mailer/mon.md"
reme shell cmd="grep -n timeout remefs://project/mailer/mon.md"
reme search query=timeout
```

| Observation | Next check |
| --- | --- |
| Direct read fails | Verify the service workspace, path spelling and read grants. A client path and a service URI can point to different machines. |
| Exact text matches but search is empty | Check the indexed Markdown roots and wait for the refresh. Inspect service logs if the index still lags. |
| A write conflicts | Reopen the latest version, reconcile and retry. Verify earlier edits before replaying a multi-file script. |
| A link is missing | Confirm that the note has a relative Markdown link to an indexed file. Plain text line numbers are not links. |

## My session has no overview yet

```bash
reme manage_agent action=list
reme list_context type=session harness=codex limit=5
reme manage_agent action=list_projects
```

1. **No session.** Verify the [watcher directory and file pattern](./connector.md). New watchers begin at the end of the log. Finish a new turn after startup.
2. **No overview path.** Activity can appear before a description is ready. Check `enabled`, `has_pending` and `running` for `auto_memory`. For repeated failures, check model settings and logs. Do not post private transcripts or credentials.
3. **No project.** Compare the working directory recorded by the harness with the [project roots](./context.md). The deepest match wins. A mapped project can exist before its first overview.
4. **Only a hand-written note.** Read it directly or use `reme search`. The session list comes from captured activity and overviews.

## A reminder did not reach me

Check `reme manage_reminder action=list status=pending`. A note can be useful without requiring an alert. Check the sending agent's task and recipient. If the message is pending, inspect the [personal assistant that delivers it](./reminder.md).

Still stuck? [Report an issue](https://github.com/agentscope-ai/ReMe/issues) with `reme version`, the preset, a sanitized reproduction and the expected and actual results.
