# Custom Jobs and Steps

Add one delivery lookup to CLI, HTTP and MCP. Two fixed records distinguish server acceptance (`accepted`) from receipt by the addressee (`delivered`).

Activate the [development environment](../developers.md#next) and start in an empty directory outside the repository. No mailbox or model is needed.

## Start with a built-in command {#version}

```bash
reme start config=file_system job=version
```

A **Job** names the task. A **Step** does the work. Find `version:` in the [preset](../../../reme/builtin/config/file_system.yaml). It takes no arguments and runs one step. [VersionStep](../../../reme/steps/system/version.py) puts the version into `response.answer` for the terminal to display.

## 1. Create a plugin {#package}

```bash
mkdir -p status-demo/mail_status
cd status-demo
```

Create `pyproject.toml` in `status-demo/`. Select the installed plugin by `mail-status` and import its Python package as `mail_status`.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-status"
version = "0.1"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-status = "mail_status"

[tool.setuptools]
packages = ["mail_status"]

[tool.setuptools.package-data]
mail_status = ["plugin.yaml"]
```

## 2. Implement the lookup {#step}

Save as `mail_status/__init__.py`.

```python
from reme.steps.base_step import BaseStep


class MailStatusStep(BaseStep):
    async def execute(self):
        mail_id = self.context["mail_id"]
        response = self.context.response
        status = {42: "accepted", 43: "delivered"}.get(mail_id)
        if status is None:
            response.success = False
            response.answer = f"No record for mail {mail_id}"
        else:
            response.answer = {"mail_id": mail_id, "status": status}
        return response
```

Each [invocation](../../../reme/jobs/base.py) builds a fresh step. Keep arguments and results in the current `context`. Storing a mail ID on the class would let concurrent calls interfere.

## 3. Name the command and define its input {#job}

Use the Job name `mail_status` in configuration and CLI calls. MCP adds the reserved `reme_` prefix when registering `reme_mail_status`.

Save this as `mail_status/plugin.yaml`. Map `mail_status_step` to the class, then use it in the `mail_status` job.

```yaml
backends:
  mail_status_step: mail_status:MailStatusStep
application_defaults:
  jobs:
    mail_status:
      backend: base
      exposure: tool
      description: Look up one mail delivery status by numeric ID.
      description_zh: 按邮件编号查询投递状态。
      parameters:
        type: object
        additionalProperties: false
        required: [mail_id]
        properties:
          mail_id: {type: integer, minimum: 1}
      steps:
        - backend: mail_status_step
```

`required` makes the ID mandatory. `minimum` sets its lower bound. `additionalProperties: false` rejects unknown keys and activates the job's schema check here. A typo like `mailid` fails before lookup. A valid but unknown ID reaches the step.

Create `status.yaml` beside `pyproject.toml`. Limit the demo service to health checks and the lookup.

```yaml
extends: file_system
plugins: [mail-status]
service:
  jobs: [health_check, mail_status]
```

## 4. Try a local call and three service clients {#verify}

```bash
reme plugins validate .
python -m pip install -e .
reme start config=status.yaml workspace_dir=./demo job=mail_status mail_id=42
```

The local call returns `accepted` and exits. Now start the service and leave it running.

```bash
reme start config=status.yaml workspace_dir=./demo
```

In the same environment in terminal two, query through CLI, HTTP and MCP in order.

```bash
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
reme mail_status backend=mcp \
  host=127.0.0.1 port=2333 mail_id=42
```

Expect `accepted`, `delivered` and `accepted` in order. HTTP returns the result in `answer`. Run the next commands individually. The first two deliberately fail.

```bash
reme mail_status mail_id=0
reme mail_status mail_id=99
reme mail_status mail_id=43
```

`0` fails the minimum check. `99` passes validation but has no record. `43` still returns `delivered`. Stop the service with Ctrl+C.

## Who can call it? {#visibility}

Change `exposure` in `mail_status/plugin.yaml`. Adjust `service.jobs` in `status.yaml` as shown, then restart the service.

| `exposure` | `service.jobs` | [HTTP](../../../reme/services/http/routes.py) and default CLI | [MCP](../../../reme/services/mcp/tools.py) |
| --- | --- | --- | --- |
| `internal` | `[health_check]` | Hidden | Hidden |
| `http` | `[health_check, mail_status]` | Available | Hidden |
| `tool` | `[health_check, mail_status]` | Available | Available |

Leaving `mail_status` in the list with `internal` causes [startup validation](../../../reme/core/job_scope.py) to fail. This table covers ordinary jobs. See [service permissions](../runtime.md) for other types. For a real mailbox, also check that the caller may read the requested message.

## How do steps work together? {#dependencies}

Steps run in order and share the current `context`. Pass data explicitly between them. Setting `success = False` leaves subsequent steps in the sequence. Raise an exception to abort. See [collection and processing](./domain_context_agent.md#schedule).

The application starts and closes long-lived connections. Follow the [collection step](../../../reme/steps/connector/collection.py) to declare a [`Ref`](../../../reme/core/dependencies.py) and name its instance in YAML. [Check the wheel](./testing.md#wheel) for `mail_status/plugin.yaml`.
