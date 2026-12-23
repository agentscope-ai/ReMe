# Custom Jobs and Steps

Give the terminal, a web app and an agent one way to ask what happened to message 42. We'll build `reme mail_status mail_id=42` using two fixed records. No mailbox or model needed.

Follow [the installation steps](./index.md#install) for ReMe itself, skipping Auto Finance. Keep this environment active and start in an empty directory outside the checkout.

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
version = "0.1.0"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-status = "mail_status"

[tool.setuptools]
packages = ["mail_status"]

[tool.setuptools.package-data]
mail_status = ["plugin.yaml"]
```

## 2. Implement the lookup {#step}

Save this as `mail_status/__init__.py`. The server accepted message 42. Only message 43 has confirmed delivery.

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

[Each call](../../../reme/jobs/base.py) builds fresh steps. Keep arguments and results in the call's [context](../../../reme/core/context.py). A class variable holding the last ID would be shared across concurrent requests.

## 3. Name the command and define its input {#job}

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

Look for `accepted`. The local process has exited. Now start the service and leave it running.

```bash
reme start config=status.yaml workspace_dir=./demo
```

Activate the same environment in another terminal. Use the default local port to try the CLI, direct HTTP and MCP in order.

```bash
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
reme mail_status backend=mcp transport=streamable-http \
  host=127.0.0.1 port=2333 mail_id=42
```

Expect `accepted`, `delivered` and `accepted`. HTTP puts the result under `answer`. Try two failures and then a valid record.

```bash
reme mail_status mail_id=0
reme mail_status mail_id=99
reme mail_status mail_id=43
```

The first fails validation, the second reports `No record for mail 99` and the third still returns `delivered`. Stop the server with Ctrl+C.

## Who can call it? {#visibility}

Keep the command in `service.jobs`. Change `exposure` in the manifest, restart and retry the three clients.

| `exposure` | Service CLI and [HTTP](../../../reme/services/http/routes.py) | [MCP tool](../../../reme/services/mcp/tools.py) |
| --- | --- | --- |
| `internal` | No | No |
| `http` | Yes | No |
| `tool` | Yes | Yes |

This table covers the example's regular job. `service.jobs: []` exposes no jobs. MCP also skips streams. [Call scopes](../../../reme/core/job_scope.py) can restrict access further. Before connecting a mailbox, check the caller's permission for each message. Knowing its ID proves nothing about access.

## How do steps work together? {#dependencies}

See the [domain agent](./domain_context_agent.md#schedule). One step collects messages and the next reviews them. Steps run in order and share a context. Return values do not automatically become arguments. Setting `success = False` alone does not stop later steps. Check prerequisites or raise an exception to abort.

For persistent connections, follow the [collection step](../../../reme/steps/connector/collection.py). Declare the component type with [Ref](../../../reme/core/dependencies.py) and select an instance in the step's YAML, for example `connector: mail_events`. The application owns the connection lifecycle.

Before sharing, follow the [wheel checks](./testing.md#wheel). Build from `status-demo/` and look for `mail_status/plugin.yaml`. Install in another environment and query message 42 again using `status.yaml`.
