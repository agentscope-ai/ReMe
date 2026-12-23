# Test and package a plugin

Auto Finance works on your machine, but someone else cannot find it after installation. Check three things separately. Can ReMe load the source? Does the plugin handle an event correctly? Did the package include the code and configuration?

Try the checks with [Auto Finance](./auto-finance.md), then adapt them to your plugin. Tests use simulated inputs and temporary workspaces. Installing dependencies may need network access. No model key is required.

## 1. Identify the installed copy {#source}

Open Bash or Zsh at the repository root with a Python 3.11+ virtual environment active. Validation imports plugin code, so use trusted sources.

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
reme plugins validate ./plugins/auto-finance
reme plugins validate auto-finance
reme plugins show auto-finance
```

Both checks should print `Valid ReMe plugin: auto-finance`. The first reads the source directory. The second discovers the installed plugin. Match the three names in `show` to their uses.

In `show`, expect `reme-auto-finance` under `Distribution`, `reme_auto_finance` under `Entry point` and `run_auto_finance` under `Default jobs`. See [the manifest guide](./manifest.md#entry) for where the names originate.

**Only the directory passes?** Compare `command -v reme` with `python -m pip --version`. Inspect the `reme.plugins` entry in [pyproject.toml](../../../plugins/auto-finance/pyproject.toml). Reinstall after changing entry points. [Validation](../../../reme/plugin/validation.py) checks imports and configuration. The next step tests behavior.

## 2. Send the same event twice {#tests}

A bulletin appears twice, then its publisher corrects it. Matching only the headline could hide the correction. Treating every poll as new would repeat old news. Run the revision case, then the full suite.

```bash
python -m pytest plugins/auto-finance/tests -q -k same_source_revision
python -m pytest plugins/auto-finance/tests -q --tb=short
```

Expect `1 passed` for the first command. `deselected` counts unrelated cases. Follow [these tests](../../../plugins/auto-finance/tests/test_auto_finance.py) for your plugin. Use `tmp_path` for separate workspaces, control the clock and replace external calls and model replies while keeping real jobs and inboxes.

| Input | Expected outcome |
| --- | --- |
| Duplicate story followed by a revision | Process the original once and keep the correction |
| No fresh messages or market data | Skip the model and preserve the notes |
| One provider times out | Keep its previous position and process healthy feeds |
| A reminder was saved before interruption | Resume processing and check for a single identical reminder |

For a smaller starting point, adapt the [mail agent test](./domain_context_agent.md). It also checks exactly which message the agent read.

## 3. Inspect the wheel for missing files {#wheel}

An editable install reads your checkout, so a missing `agent.yaml` in a release can go unnoticed. A wheel is the `.whl` file you can distribute. Build both the current ReMe checkout and the plugin into a fresh temporary directory.

```bash
out="$(mktemp -d)"
python -m pip wheel --no-deps -w "$out" . ./plugins/auto-finance
python -m zipfile -l "$out"/reme_auto_finance-*.whl
```

`--no-deps` skips building dependency wheels here. Dependencies will still be installed later. Alongside the Python files, look for these entries.

- `*.dist-info/entry_points.txt` makes the plugin discoverable by name.
- `reme_auto_finance/plugin.yaml` declares the components and scheduled job.
- `reme_auto_finance/agent.yaml` contains the default task.

If YAML files are missing, check `[tool.setuptools.package-data]` and rebuild. A step-only plugin does not need an agent template.

**Getting `Multiple top-level packages` after running a demo?** Automatic package discovery can pick up `logs/` and workspace directories. For a flat layout like the [mail lookup example](./job_step.md#package), specify `packages = ["mail_status"]` under `[tool.setuptools]` with your package name. Keep your workspace, rebuild and check that no logs or notes appear in the archive.

## 4. Test as a first-time user {#install}

Keep the same terminal so `$out` still points to the wheels. Parentheses run these commands in a subshell. When it exits, your directory and environment are restored.

```bash
(
  set -e
  cd "$out"
  unset PYTHONPATH
  python -m venv check
  source check/bin/activate
  python -m pip install "reme-ai[core]" ./reme_ai-*.whl ./reme_auto_finance-*.whl
  python -m pip check
  reme plugins validate auto-finance
  reme plugins show auto-finance
  reme start 'plugins=["auto-finance"]' job=manage_agent \
    action=get_task agent_name=auto-finance workspace_dir=./workspace
)
```

Expect no dependency conflicts, `run_auto_finance` under `show`, and a full `task` with `source` set to `default`. This one-shot local job proves the installed package provides its task. It does not start polling or evaluate live feeds or model quality.

If only the final command fails, find the missing filename in the error and compare it with the wheel contents. Continue to [Auto Finance](./auto-finance.md) to try the live service.

## Which parts change for your own plugin? {#custom}

Run the build command at the ReMe repository root. Replace `./plugins/auto-finance` with your plugin’s absolute path and keep `.` to build ReMe. Install your own wheel instead of the finance wheel. Choose a final check that exercises your plugin.

Copy configuration and test data to the temporary directory, leaving the plugin source behind. For the watcher, place `sessions/mail.jsonl` there and run this command from that directory. Validation needs this variable too, so set it again in a new terminal.

```bash
export MAIL_SAMPLE_ROOT="$PWD"
```

| Example | Validate by name | Exercise the installed copy |
| --- | --- | --- |
| Conversation logs | `reme plugins validate mail-plugin` | [Poll twice](./harness_connector.md#verify), append a turn and check for duplicates |
| Domain agent | `reme plugins validate auto-mail` | [Read the default task](./domain_context_agent.md#verify) to verify the template ships |
| Storage | `reme plugins validate catalog-demo` | [Read a file and try a write](./storage_backend.md#verify) to verify read-only access |
| Command | `reme plugins validate mail-status` | [Check a delivery](./job_step.md#verify), then try an invalid ID |

Include the commands and results in your [pull request](../../../CONTRIBUTING.md).
