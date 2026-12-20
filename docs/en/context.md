# Share context across sessions

Map two checkouts to one project. First [configure the model and approved inputs](./configuration.md). Save this as `mailer.yaml`, replacing the sample directories with absolute working directories from the source machine’s logs.

```yaml
extends: default
components:
  context_agent:
    project_context_agent:
      projects:
        mailer: [/work/mailer, /work/mailer-review]
```

Stop the old service and run `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context`. Verify the mapping, then complete a new session under an approved source. Allow collection and processing to finish before querying overviews.

```bash
reme list_projects
reme list_context type=project project_name=mailer
reme list_context type=session harness=codex limit=5
reme list_context type=global
```

Session results omit `working_directories` when no directory is known and `project_names` when no project matches.

The deepest matching ancestor wins. If a project appears without an overview, inspect the logged working directory, [collection start position](./connector.md), agent status and index refresh. For manually written notes use `reme search`.

## Verify a handoff

Find the decision in the project overview and its evidence in the session overview. For stored session excerpts, use the returned read command and generation information to avoid quoting a replaced log. State when a source is outside your access scope.
