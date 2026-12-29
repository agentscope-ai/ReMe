# 自定义 Job 与 Step

给 CLI、HTTP 和 MCP 增加同一条投递状态查询。用两条固定记录区分服务端已接收（`accepted`）和收件人已收到（`delivered`）。

准备好[开发环境](../developers.md#next)，从仓库外的空目录开始。无需模型或邮箱。

## 先看一条现成命令 {#version}

```bash
reme run 'plugins=["file-system"]' version
```

**Job 是别人能点名要做的事，Step 是具体怎么做。** 在[内置配置](../../../app/src/builtin/config/default.yaml)里搜 `version:`。这个 Job 不收参数，只有一个 Step。[VersionStep](../../../app/src/steps/system/version.py) 取出版本号，放进 `response.answer`，你就在终端看到了它。

## 1. 建一个小插件 {#package}

```bash
mkdir -p status-demo/mail_status/steps
cd status-demo
touch mail_status/__init__.py mail_status/steps/__init__.py
```

在 `status-demo/` 创建 `pyproject.toml`。插件名 `mail-status` 用于安装后选择插件，包名 `mail_status` 用于导入 Python 代码。

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "reme-mail-status"
version = "0.1"
dependencies = ["reme-ai>=0.5,<0.6", "reme-app>=0.1,<0.2", "pydantic>=2,<3"]

[project.entry-points."reme.plugins"]
mail-status = "mail_status"

[tool.setuptools]
packages = ["mail_status", "mail_status.steps"]

[tool.setuptools.package-data]
mail_status = ["plugin.yaml"]
```

## 2. 写查询逻辑 {#step}

保存为 `mail_status/steps/status.py`。

```python
from pydantic import Field

from reme_app import BaseStep, Request, register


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

输入模型同时用于请求校验、CLI 帮助和 MCP 参数。每次调用都会创建新的 Step。框架把返回值放入 `answer`。

## 3. 声明 Job {#job}

保存为 `mail_status/plugin.yaml`。清单指向定义 Step 的模块。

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

在 `pyproject.toml` 旁保存 `status.yaml`。

```yaml
plugins:
  - mail-status
```

## 4. 验证插件 {#verify}

```bash
python -m pip install -e .
reme plugin list name=mail-status
reme config check config=status.yaml
reme run config=status.yaml workspace.root=./demo mail_status mail_id=42
reme start config=status.yaml workspace.root=./demo
```

本地调用返回 `accepted`。在另一个终端检查运行中的服务。

```bash
reme help name=mail_status
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/jobs/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
```

在 [MCP 客户端](../mcp.md)里调用 `mail_status`，先传 `{"mail_id":42}`。用下面的输入区分校验和业务结果。传 `--json` 可以在 CLI 看到完整响应。

| `mail_id` | 预期结果 | 由谁决定 |
| --- | --- | --- |
| `0` | 参数校验失败 | `Lookup` 在执行 Step 前要求正整数 |
| `42` / `43` | `accepted` / `delivered` | `execute` 找到记录 |
| `99` | `unknown`，`found=false` | Step 正常执行，没查到记录 |

## 谁能调用？ {#visibility}

用 `jobs.mail_status.expose=false` 将 Job 限制在应用内部。用 `enabled=false` 完全停止执行。详见[服务权限](../runtime.md)。

## 多个 Step 怎么配合？ {#dependencies}

从 `ctx.request` 读取输入。中间值放在 `ctx.values` 中，诊断信息写入 `ctx.metadata`，直接返回最终结果。Step 上的 [Ref](../../../app/src/core/dependencies.py) 负责注入组件实例。参见[采集与整理](./domain_context_agent.md#schedule)和[打包](./testing.md#wheel)。
