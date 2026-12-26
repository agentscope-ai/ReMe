# 插件清单与配置

服务通过入口名 `auto-finance` 找到 Python 包，再把插件默认值与本次启动配置合并。三个文件各管一件事。

| 文件 | 决定什么？ | 什么时候改？ |
| --- | --- | --- |
| [pyproject.toml](../../../plugins/auto-finance/pyproject.toml) | 安装后，ReMe 用什么名字找到这个包 | 改插件名、依赖或打包内容 |
| [plugin.yaml](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | 这个包提供哪些功能，默认怎样配合工作 | 增加实现类，或调整所有使用者的默认设置 |
| [finance-demo.yaml](./index.md#start) | 我这次运行选哪些插件，哪些地方要改 | 只想改自己服务里的开关或运行时间 |

## 1. ReMe 怎么知道该找哪个包？ {#entry}

以下是 [`pyproject.toml`](../../../plugins/auto-finance/pyproject.toml) 中与发现和打包有关的部分。

```toml
[project]
name = "reme-auto-finance"

[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"

[tool.setuptools.package-data]
reme_auto_finance = ["*.yaml"]
```

- `reme-auto-finance` 是安装包名，用 `python -m pip show reme-auto-finance` 查安装位置。
- `auto-finance` 是 [ReMe 查找的入口](../../../reme/plugin/installed.py)。改入口后需要重新安装。
- `reme_auto_finance` 是 Python 包。`*.yaml` 将清单和[任务模板](../../../plugins/auto-finance/src/reme_auto_finance/agent.yaml)一同打包。

## 2. 看懂 plugin.yaml 的两部分 {#manifest}

[清单解析器](../../../reme/plugin/manifest.py)只接受两个顶层字段。`backends` 给实现类起名字，`application_defaults` 负责把它们用起来。两项都可以省略。下面分段读同一份清单，片段省略了部分配置。

### backends 里写的是谁来做 {#backends}

```yaml
backends:
  finance_sources: reme_auto_finance.connector:FinanceConnector
  auto-finance: reme_auto_finance.agent:FinanceAgent
```

`backend: finance_sources` 指向 [`connector.py`](../../../plugins/auto-finance/src/reme_auto_finance/connector.py) 中的 `FinanceConnector` 类，另一项指向 [`agent.py`](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) 中的助手。

在 `plugin.yaml` 中声明插件后端，只有启用插件的应用能用到它们。加载插件包前，内置注册表已经冻结，插件使用 `@R.register(...)` 会报错。

### application_defaults 里写的是怎么配合 {#defaults}

```yaml
application_defaults:
  components:
    connector:
      finance_sources:
        backend: finance_sources
        inbox: auto-finance
    inbox:
      auto-finance: {backend: message, min_items: 1}
    context_agent:
      auto-finance:
        backend: auto-finance
        personal_agent_id: remy
  jobs:
    run_auto_finance:
      backend: cron
      cron: "*/5 * * * *"
      steps:
        - {backend: collect_connector_step, connector: finance_sources}
        - {backend: run_context_agent_step, context_agent: auto-finance}
```

每 5 分钟，`run_auto_finance` 先采集事件，再让助手读取收件箱。`min_items: 1` 表示一条输入即可处理。助手可更新笔记，必要时再给 `remy` [发提醒](../reminder.md)。

`connector: finance_sources` 选实例，`backend: finance_sources` 选实现类。把实例改名为 `morning_news` 时，同步改步骤中的 `connector`，保留 `backend`。

## 3. 只改自己服务的运行间隔 {#override}

[安装插件](./index.md#install)后，把仓库根目录的 `finance-demo.yaml` 改成下面这样。先保持任务停用，只检查 10 分钟的间隔是否生效。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance:
    enabled: false
    cron: "*/10 * * * *"
```

在同一环境读取合并结果，无需启动服务。

```bash
python - <<'PY'
from reme.config import resolve_app_config
from reme.plugin import resolve_plugin_runtime

config = resolve_app_config(config="finance-demo.yaml", log_config=False)
merged = resolve_plugin_runtime(config).config
job = merged["jobs"]["run_auto_finance"]
print(job["enabled"], job["cron"])
print([step["backend"] for step in job["steps"]])
PY
```

```text
False */10 * * * *
['collect_connector_step', 'run_context_agent_step']
```

`False` 表示任务还是关着的。时间已经改成 10 分钟，两步操作都保留了。试着只删掉 `cron` 那一行再运行，间隔就会回到插件默认的 5 分钟。

要真实运行，先按 [Auto Finance 指南](../../../plugins/auto-finance/README.md)配置模型和数据源，再把 `run_auto_finance.enabled` 改成 `true`，重启服务。聊天采集的两个开关可以继续关闭。

## 4. 同一项配置写了几次，最后用哪份？ {#priority}

[插件管理器](../../../reme/plugin/manager.py)先按 `plugins` 列表顺序合并各插件的默认值，再应用 ReMe 的配置。碰到同一项普通设置时，后面的优先。

| 从先到后 | 这一步做什么 |
| --- | --- |
| 插件默认值 | 多个插件设置同一个值时，后面的插件优先 |
| 预设和自己的 YAML | 先读 `extends` 继承的内容，再应用当前文件的设置 |
| 启动参数 | 临时指定的同名设置优先。下次没带这个参数，就回到配置文件的值 |

[合并规则](../../../reme/config/loader.py)里有三个容易踩坑的地方。

- **只改一项，其他项通常保留。** 刚才改了 `cron`，原来的 `steps` 仍然在。
- **列表会整份替换。** 如果你重写 `steps` 时只留了第二步，第一步就没了。`plugins` 和 `job_tools` 也一样。
- **给同一个组件换实现时，旧实现的专属设置不会自动沿用。** 比如换存储后端，要按新后端的要求重新检查连接参数。

## 出错时，先看哪一层？ {#errors}

| 现象 | 先查什么 |
| --- | --- |
| 提示 `is not installed` | 在启动服务的环境里运行 `reme plugins list`，核对入口名和 Python 路径。见[安装排查](./index.md#troubleshooting)。 |
| 提示 `requires a package-only entry point` | 把入口右侧改为包名，`模块:类` 写在 `backends` 里，再重新安装。 |
| 出现 `unknown keys` | 看 `plugin.yaml` 的缩进。`components` 和 `jobs` 都要放在 `application_defaults` 下。 |
| 出现 `cannot load backend` | 检查模块路径、类名和依赖，在同一环境里重新执行 `reme plugins validate auto-finance`。 |
| 两个插件单独能用，放一起报重名 | 检查是否重复选了同一个插件，或两个包在[同一类组件下注册了同名实现](../../../reme/core/registry.py)。配置优先级不能解决代码重名。 |

接下来选一个例子就行。想从最少的代码开始，可以[加一条命令](./job_step.md)。要让 ReMe 读懂新数据，先分清是[对话日志](./harness_connector.md)还是[业务事件](./domain_context_agent.md)。文件已经在别处，就看[接入存储后端](./storage_backend.md)。
