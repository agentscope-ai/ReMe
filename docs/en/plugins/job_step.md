# Custom Jobs and Steps

Add one delivery lookup to CLI, HTTP and MCP. Two fixed records distinguish server acceptance (`accepted`) from receipt by the addressee (`delivered`).

Use the [development environment](../developers.md#next) and start in an empty directory outside the repository. No mailbox or model is needed.

## Start with a built-in command {#version}

```bash
reme run config=file_system version
```

A **Job** names the task. A **Step** does the work. Find `version:` in the [preset](../../../reme/app/builtin/config/default.yaml). It takes no arguments and runs one step. [VersionStep](../../../reme/app/steps/system/version.py) puts the version into `response.answer` for the terminal to display.

## 1. Create a plugin {#package}

```bash
mkdir -p status-demo/mail_status/steps
cd status-demo
touch mail_status/__init__.py mail_status/steps/__init__.py
```

Create `pyproject.toml` in `status-demo/`. Select the installed plugin by `mail-status` and import its Python package as `mail_status`.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-status"
version = "0.1"
dependencies = ["reme-ai>=0.5,<0.6", "pydantic>=2,<3"]

[project.entry-points."reme.plugins"]
mail-status = "mail_status"

[tool.setuptools]
packages = ["mail_status", "mail_status.steps"]

[tool.setuptools.package-data]
mail_status = ["plugin.yaml"]
```

## 2. Implement the lookup {#step}

Save as `mail_status/steps/status.py`.

```python
from pydantic import Field

from reme.app import BaseStep, Request, register


class Lookup(Request):
    mail_id: int = Field(gt=0)


@register("mail_status_step")
class MailStatusStep(BaseStep):
    input_model = Lookup

    async def execute(self, ctx):
        mail_id = ctx.request.mail_id
        status = {42: "accepted", 43: "delivered"}.get(mail_id, "unknown")
        ctx.metadata["found"] = status != "unknown"
        return {"mail_id": mail_id, "status": status}
```

The input model validates requests and generates CLI help and MCP parameters. Each call gets a new Step. The framework places the return value in `answer`.

## Declare the Job {#job}

Save this as `mail_status/plugin.yaml`. The manifest points to the module defining the Step.

```yaml
backends:
  - steps.status
defaults:
  jobs:
    mail_status:
      description: Look up a delivery by numeric ID.
      description_zh: 按编号查询投递状态。
      steps:
        - backend: mail_status_step
```

Save `status.yaml` alongside `pyproject.toml`.

```yaml
plugins:
  - mail-status
```

## Test the plugin {#verify}

```bash
python -m pip install -e .
reme plugin list name=mail-status
reme config check config=status.yaml
reme run config=status.yaml workspace.root=./demo mail_status mail_id=42
reme start config=status.yaml workspace.root=./demo
```

The local call returns `accepted`. In another terminal, check the running service.

```bash
reme help name=mail_status
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/jobs/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
```

The HTTP result contains `delivered`. In an [MCP client](../mcp.md), call `mail_status` with `{"mail_id":42}`. Try `0` to check input rejection and `99` for a valid lookup with an unknown result.

## Who can call it? {#visibility}

Set `jobs.mail-status.mail_status.expose=false` to keep a Job internal. Set `enabled=false` to stop execution entirely. See [service permissions](../runtime.md).

## Sharing state {#dependencies}

Read inputs from `ctx.request`. Pass intermediate values through `ctx.values`. Use `ctx.metadata` for diagnostics and return the final result. A [Ref](../../../reme/app/core/dependencies.py) on the Step resolves a component instance. See [collection and review](./domain_context_agent.md#schedule) and [packaging](./testing.md#wheel).
