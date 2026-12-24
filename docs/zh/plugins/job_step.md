# 自定义 Job 与 Step

给 CLI、HTTP 和 MCP 增加同一条投递状态查询。用两条固定记录区分服务端已接收（`accepted`）和收件人已收到（`delivered`）。

激活[开发环境](../developers.md#next)，从仓库外的空目录开始。无需模型或邮箱。

## 先看一条现成命令 {#version}

```bash
reme start config=file_system job=version
```

**Job 是别人能点名要做的事，Step 是具体怎么做。** 在[内置配置](../../../reme/builtin/config/file_system.yaml)里搜 `version:`。这个 Job 不收参数，只有一个 Step。[VersionStep](../../../reme/steps/system/version.py) 取出版本号，放进 `response.answer`，你就在终端看到了它。

## 1. 建一个小插件 {#package}

```bash
mkdir -p status-demo/mail_status
cd status-demo
```

在 `status-demo/` 创建 `pyproject.toml`。插件名 `mail-status` 用于安装后选择插件，包名 `mail_status` 用于导入 Python 代码。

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

## 2. 写查询逻辑 {#step}

保存为 `mail_status/__init__.py`。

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

[每次调用](../../../reme/jobs/base.py)都会新建 Step。参数和结果放在本次调用的 `context` 里。用类变量保存邮件编号会让并发请求互相干扰。

## 3. 给命令起名，规定怎么调用 {#job}

配置和 CLI 都用原始 Job 名 `mail_status`。`reme_` 是保留前缀，由 MCP 注册工具时添加，工具名为 `reme_mail_status`。

保存为 `mail_status/plugin.yaml`。先把 `mail_status_step` 指向刚写的类，再让 `mail_status` 这个 Job 用它。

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

`required` 要求传编号，`minimum` 限制最小值，`additionalProperties: false` 拒绝多余字段并启用这里的参数校验。拼错成 `mailid` 时，Job 会在查询前拦住它。编号合法但查不到记录，才由 Step 返回失败。

在 `pyproject.toml` 旁创建 `status.yaml`。只让演示服务提供健康检查和新命令。

```yaml
extends: file_system
plugins: [mail-status]
service:
  jobs: [health_check, mail_status]
```

## 4. 先在本地试，再从三个入口调用 {#verify}

```bash
reme plugins validate .
python -m pip install -e .
reme start config=status.yaml workspace_dir=./demo job=mail_status mail_id=42
```

本地调用返回 `accepted` 后进程退出。接下来启动服务并保持运行。

```bash
reme start config=status.yaml workspace_dir=./demo
```

激活终端二的同一环境。依次从 CLI、HTTP 和 MCP 查询。

```bash
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
reme mail_status backend=mcp \
  host=127.0.0.1 port=2333 mail_id=42
```

预期依次返回 `accepted`、`delivered`、`accepted`。HTTP 结果在 `answer` 里。接下来逐条运行，前两条故意触发错误。

```bash
reme mail_status mail_id=0
reme mail_status mail_id=99
reme mail_status mail_id=43
```

`0` 不满足参数的最小值要求。`99` 通过校验，但 Step 找不到记录。`43` 仍返回 `delivered`。测试后按 Ctrl+C 停止服务。

## 谁能调用？ {#visibility}

在 `mail_status/plugin.yaml` 切换 `exposure`，按下表同步修改 `status.yaml` 的 `service.jobs`，再重启服务。

| `exposure` | `service.jobs` | [HTTP](../../../reme/services/http/routes.py) 和默认 CLI | [MCP](../../../reme/services/mcp/tools.py) |
| --- | --- | --- | --- |
| `internal` | `[health_check]` | 不开放 | 不开放 |
| `http` | `[health_check, mail_status]` | 可用 | 不开放 |
| `tool` | `[health_check, mail_status]` | 可用 | 可用 |

`internal` 时若仍在列表里保留 `mail_status`，[服务启动检查](../../../reme/core/job_scope.py)会拒绝这份配置。表中只列普通 Job，其他类型见[服务权限](../runtime.md)。接真实邮箱前，还要检查调用者是否有权读取该邮件。

## 多个步骤怎么配合？ {#dependencies}

`steps` 按顺序执行，共享本次调用的 `context`。前一步的返回值不会自动成为下一步的参数。设置 `success = False` 后仍会执行后续步骤，需要中断时抛出异常。例子见[采集和处理事件](./domain_context_agent.md#schedule)。

长期连接由应用负责启停。参考[采集步骤](../../../reme/steps/connector/collection.py)用 [`Ref`](../../../reme/core/dependencies.py) 声明依赖，在 YAML 里指定实例名。发布前[检查安装包](./testing.md#wheel)包含 `mail_status/plugin.yaml`。
