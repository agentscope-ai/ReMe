# 插件清单与配置

[上一页](./index.md#start)只写了 `plugins: [auto-finance]`，ReMe 就能找到助手。你没有在启动命令里写 Python 文件的位置，也没写怎么收新闻。那这些信息从哪儿来？

沿着三个文件就能找到答案。下面以仓库里的 Auto Finance 为例。前两份是插件作者写的，最后一份由启动服务的人决定。

| 文件 | 决定什么？ | 什么时候改？ |
| --- | --- | --- |
| [pyproject.toml](../../../plugins/auto-finance/pyproject.toml) | 安装后，ReMe 用什么名字找到这个包 | 改插件名、依赖或打包内容 |
| [plugin.yaml](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) | 这个包提供哪些功能，默认怎样配合工作 | 增加实现类，或调整所有使用者的默认设置 |
| [finance-demo.yaml](./index.md#start) | 我这次运行选哪些插件，哪些地方要改 | 只想改自己服务里的开关或运行时间 |

## 1. ReMe 怎么知道该找哪个包？ {#entry}

在插件目录 `plugins/auto-finance/` 下打开 `pyproject.toml`。下面只摘出和插件发现有关的几行。

```toml
[project]
name = "reme-auto-finance"

[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"

[tool.setuptools.package-data]
reme_auto_finance = ["*.yaml"]
```

- `reme-auto-finance` 是安装包的名字。查它装到了哪里，用 `python -m pip show reme-auto-finance`。
- `auto-finance` 是登记给 ReMe 的入口名。你在 `plugins` 列表里填它，ReMe 就到当前 Python 环境里[查这个入口](../../../reme/core/entry_point.py)。
- 右边的 `reme_auto_finance` 是 Python 包。ReMe 进这个包找 `plugin.yaml`。这里填到包名为止，具体类名留给下一步。
- `*.yaml` 让安装包带上 `plugin.yaml` 和 [agent.yaml](../../../plugins/auto-finance/src/reme_auto_finance/agent.yaml)。前者描述插件，后者包含助手的任务说明。

如果你正在写自己的插件，改完入口名要重新安装。只改源码里的文件夹名字，已经装好的入口不会跟着变。

## 2. 看懂 plugin.yaml 的两部分 {#manifest}

[清单解析器](../../../reme/plugin/manifest.py)只接受两个顶层字段。`backends` 给实现类起名字，`application_defaults` 负责把它们用起来。两项都可以省略。下面分段读同一份清单，片段省略了部分配置。

### backends 里写的是谁来做 {#backends}

```yaml
backends:
  finance_sources: reme_auto_finance.connector:FinanceConnector
  auto-finance: reme_auto_finance.agent:FinanceAgent
```

以第一行为例。以后配置里选 `backend: finance_sources`，ReMe 就去 `reme_auto_finance.connector` 模块找 `FinanceConnector` 类。冒号左边是模块，右边是类。打开 [connector.py](../../../plugins/auto-finance/src/reme_auto_finance/connector.py) 可以看它怎样取数据，打开 [agent.py](../../../plugins/auto-finance/src/reme_auto_finance/agent.py) 可以看助手怎样处理材料。

### application_defaults 里写的是怎么配合 {#defaults}

```yaml
application_defaults:
  components:
    connector:
      finance_sources:
        backend: finance_sources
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
        - {backend: collect_connector_step, connector: finance_sources, inbox: auto-finance}
        - {backend: run_context_agent_step, context_agent: auto-finance}
```

从最下面的 `steps` 往上读。假设一条公告把发布日期从周五改成下周一。

1. `run_auto_finance` 默认每 5 分钟执行一次。第一步用名叫 `finance_sources` 的采集器取数据，把新消息交给 `auto-finance` 收件箱。
2. 第二步让 `auto-finance` 助手处理消息。`min_items: 1` 表示一条输入就够了，实际处理仍要等任务执行。
3. 助手可以把日期变更写进记忆。如果这件事需要用户关注，它还可以按任务要求给 `remy` 发[提醒](../reminder.md)。更新笔记和发提醒是两个独立决定。

这里有两个 `finance_sources`。`connector` 下面的是这个采集器的名字，`backend` 后面的是它使用的实现。比如把采集器改名叫 `morning_news`，第一步也要改成 `connector: morning_news`，`backend: finance_sources` 可以保持原样。

## 3. 只改自己服务的运行间隔 {#override}

假设你想每 10 分钟检查一次。先按[上一页](./index.md#install)安装插件。在仓库根目录，把 `finance-demo.yaml` 改成下面这样。我们仍然关着定时任务，只检查配置。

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

在同一个 Python 环境运行下面的代码。它会导入插件并读取合并结果，打印任务开关、时间和执行步骤。不会启动服务，也不用等定时任务。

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
