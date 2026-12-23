# 自定义 Job 与 Step

想让终端、网页和 Agent 都能问“42 号邮件怎么样了”？我们加一条 `reme mail_status mail_id=42` 命令。先用两条固定记录验证调用过程，不连邮箱，也不用模型。

先按[开发入门](./index.md#install)装好仓库里的 ReMe，跳过安装 Auto Finance 的命令。保持这个 Python 环境，在仓库外新建一个空目录，下面从这里开始。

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
version = "0.1.0"
dependencies = ["reme-ai[core]"]

[project.entry-points."reme.plugins"]
mail-status = "mail_status"

[tool.setuptools]
packages = ["mail_status"]

[tool.setuptools.package-data]
mail_status = ["plugin.yaml"]
```

## 2. 写查询逻辑 {#step}

保存为 `mail_status/__init__.py`。42 号邮件只知道服务端已接收，43 号才确认送达。不能把这两个状态混为一谈。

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

[每次调用](../../../reme/jobs/base.py)都会新建 Step。把这次的参数和结果放在 [context](../../../reme/core/context.py) 里。不要把“上次查询的邮件编号”存在类变量里，否则两个人同时查询时可能拿错结果。

## 3. 给命令起名，规定怎么调用 {#job}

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

看到 `accepted` 就说明插件能加载。刚才进程已经退出。现在启动服务，让它保持运行。

```bash
reme start config=status.yaml workspace_dir=./demo
```

另开终端，激活同一个环境。以下命令使用默认本机端口，依次走 CLI、直接发 HTTP 请求、通过 MCP 调用。

```bash
reme mail_status mail_id=42
curl -sS http://127.0.0.1:2333/mail_status \
  -H 'Content-Type: application/json' -d '{"mail_id":43}'
reme mail_status backend=mcp transport=streamable-http \
  host=127.0.0.1 port=2333 mail_id=42
```

依次看到 `accepted`、`delivered`、`accepted`。HTTP 的结果在 `answer` 里。接着故意试两次失败，再查一条正常记录。

```bash
reme mail_status mail_id=0
reme mail_status mail_id=99
reme mail_status mail_id=43
```

第一条不符合参数要求，第二条提示 `No record for mail 99`，第三条仍然返回 `delivered`。测试完按 Ctrl+C 停掉服务。

## 谁能调用？ {#visibility}

保持 `service.jobs` 允许这条命令，改清单里的 `exposure` 并重启服务，再试上面三个入口。

| `exposure` | 服务 CLI 和 [HTTP](../../../reme/services/http/routes.py) | [MCP 工具](../../../reme/services/mcp/tools.py) |
| --- | --- | --- |
| `internal` | 不开放 | 不开放 |
| `http` | 可用 | 不开放 |
| `tool` | 可用 | 可用 |

这张表只讨论示例里的普通 Job。`service.jobs: []` 会关掉全部对外 Job，MCP 也不提供流式 Job。[调用范围](../../../reme/core/job_scope.py)还能进一步收紧权限。接真实邮箱前，要检查调用者有没有权查看这封邮件。知道编号不能证明有权读取。

## 多个步骤怎么配合？ {#dependencies}

看[领域助手](./domain_context_agent.md#schedule)的两步任务。第一步把消息放进收件箱，第二步再取出来判断。`steps` 按顺序执行，同一次调用共享 context。前一步返回的值不会自动变成下一步的参数。只设 `success = False` 也不会自动阻止后续步骤，后一步要检查前提，必须中断时可以抛出异常。

要用长期连接，可以照着[采集 Step](../../../reme/steps/connector/collection.py) 写。类里用 [Ref](../../../reme/core/dependencies.py) 声明需要哪种组件，在 YAML 的 Step 下面填实例名，例如 `connector: mail_events`。应用负责启动和关闭连接，每次查询只取来用。

准备发布时，可以用[打包教程](./testing.md#wheel)的办法检查这个插件。在 `status-demo/` 打包，确认包里有 `mail_status/plugin.yaml`。换环境安装后，再用 `status.yaml` 查一次 42 号邮件。
