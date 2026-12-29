# Test and package a plugin

Use Auto Finance to check source and installed copies, repeated events and a clean wheel installation. The tests use fixtures and need no model key.

## 1. Identify the installed copy {#source}

[Install the example plugin](./index.md#install), then run these commands at the repository root.

```bash
python -m pip show reme-auto-finance
reme config check config=default 'plugins=["auto-finance"]'
```

Check the package location against the [discovered entry point](./index.md#verify). Plan validation loads the plugin without running its schedules.

## 2. Send the same event twice {#tests}

Check repeated and corrected bulletins first, then run the whole suite.

```bash
python -m pytest plugins/auto-finance/tests -q -k same_source_revision
python -m pytest plugins/auto-finance/tests -q --tb=short
```

Expect `1 passed` for the first command. Follow the [plugin tests](../../../plugins/auto-finance/tests/test_auto_finance.py) to isolate the workspace, fix the clock and mock providers while exercising real jobs and inboxes.

| Input | Expected outcome |
| --- | --- |
| Duplicate story followed by a revision | Process the original once and keep the correction |
| No fresh messages or market data | Skip the model and preserve the notes |
| One provider times out | Keep its previous position and process healthy feeds |
| A reminder was saved before interruption | Resume processing and check for a single identical reminder |

For a smaller starting point, adapt the [mail agent test](./domain_context_agent.md). It also checks exactly which message the agent read.

## 3. Inspect the wheel for missing files {#wheel}

An editable installation reads the source tree, so a missing YAML resource can go unnoticed. Build the ReMe and plugin wheels and inspect the plugin archive.

```bash
out="$(mktemp -d)"
python -m pip wheel --no-deps -w "$out" . ./plugins/auto-finance
python -m zipfile -l "$out"/reme_auto_finance-*.whl
```

Expect two wheels. The application wheel provides ReMe and the plugin wheel provides its entry point and resources. pip resolves [the separate dependencies](../../../pyproject.toml) `reme-app` and `reme-engine` in the installation step.

`--no-deps` skips building dependencies. Check for these files alongside the code.

- `*.dist-info/entry_points.txt` makes the plugin discoverable by name.
- `reme_auto_finance/plugin.yaml` declares the components and scheduled job.
- `reme_auto_finance/components/agent.yaml` contains the default task.

If YAML files are missing, check `[tool.setuptools.package-data]` and rebuild. A step-only plugin does not need an agent template.

**Getting `Multiple top-level packages` after running a demo?** Automatic package discovery can pick up `logs/` and workspace directories. For a flat layout like the [mail lookup example](./job_step.md#package), specify `packages = ["mail_status", "mail_status.steps"]` under `[tool.setuptools]` and include every subpackage that defines a backend. Omitting `mail_status.steps` leaves the manifest pointing to a missing module. Keep your workspace, rebuild and check that no logs or notes appear in the archive.

## 4. Test as a first-time user {#install}

Stay in the same terminal to keep `out`. The subshell moves to the temporary directory, creates a clean environment and unsets `PYTHONPATH` to avoid importing the source checkout.

```bash
(
  set -e
  cd "$out"
  unset PYTHONPATH
  python -m venv check
  source check/bin/activate
  python -m pip install "reme-ai[core]" ./reme_ai-*.whl ./reme_auto_finance-*.whl
  python -m pip check
  reme config check config=default 'plugins=["auto-finance"]'
  reme plugin list name=auto-finance
  reme run config=default 'plugins=["auto-finance"]' workspace.root=./workspace \
    manage_agent action=get_task agent_name=auto-finance
)
```

Check that `pip check` finds no conflicts and the plugin details include `run_auto_finance` under `manifest.defaults.jobs`. The final local call returns `source=default` and the packaged task without starting scheduled collection or calling a model.

If only the final command fails, find the missing filename in the error and compare it with the wheel contents. Continue to [Auto Finance](./auto-finance.md) to try the live service.

## Which parts change for your own plugin? {#custom}

Substitute your plugin directory and wheel in the build and install commands. Keep `.` to build ReMe. Copy configuration and fixtures to `out`, leaving source files behind.

The previous subshell has exited. Return to the temporary directory and activate the check environment. For the harness example, prepare `sessions/mail.jsonl` and set `MAIL_SAMPLE_ROOT`.

```bash
cd "$out" && source check/bin/activate
```

For the harness example only.

```bash
export MAIL_SAMPLE_ROOT="$PWD"
```

| Example | Validate by name | Exercise the installed copy |
| --- | --- | --- |
| Conversation logs | `reme plugin list name=mail-plugin` | [Poll twice](./harness_connector.md#verify), append a turn and check for duplicates |
| Domain agent | `reme plugin list name=auto-mail` | [Read the default task](./domain_context_agent.md#verify) to verify the template ships |
| Storage | `reme plugin list name=catalog-demo` | [Read a file and try a write](./storage_backend.md#verify) to verify read-only access |
| Command | `reme plugin list name=mail-status` | [Check a delivery](./job_step.md#verify), then try an invalid ID |

Include the commands and results in your [pull request](../../../CONTRIBUTING.md).
