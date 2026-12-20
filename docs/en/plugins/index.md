# Choose a contribution path

| Goal | Starting point | What you reuse |
| --- | --- | --- |
| Read a new coding agent’s logs | [Harness Connector](./harness_connector.md) | Inboxes, session overviews and project memory |
| Turn domain events into useful memory | [Domain Context Agent](./domain_context_agent.md) | Tools, files, scheduling and reminders |
| Give an existing agent access | [Skill and CLI](../integration.md) | No plugin required |

![Add a source or process domain events](../../figure/reme5/plugins.svg)

## Install a trusted example

Run from the repository root in an isolated Python 3.11+ environment with a Rust toolchain. Validation imports declared Python backends. Only run trusted code.

Finance Watch requires `finance-mcp>=0.2.2,<0.3`. If your package index does not yet have a matching release, check out the matching source in `../finance-mcp` and append `-e ../finance-mcp` to the install command below.

```bash
python -m pip install ./rust -e ".[dev,core]" -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
reme plugins list
reme plugins show finance-watch
python -m pytest plugins/finance-watch/tests -q
```

Installation makes the plugin discoverable. To enable it, add `finance-watch` to the host’s `plugins` list and restart. Review the model and data sources in [Finance Watch](./finance-watch.md) first. To disable it, remove the entry and restart. Optionally run `reme plugins uninstall finance-watch` afterwards.

## Package structure

Under `[project.entry-points."reme.plugins"]` in `pyproject.toml`, map a name to a Python package. Include `plugin.yaml` in package data. Register classes in `backends` and declare components and jobs in `application_defaults`. Registration stays local to the host application.
