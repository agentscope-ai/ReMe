# 插件清单与配置

## 如何发现插件 {#entry}

一个 ReMe 插件在包入口旁放一份 `plugin.yaml`。名称和版本由[安装包元数据](../../../plugins/auto-finance/pyproject.toml)提供，内置插件沿用 ReMe 包的版本。

```toml
[project.entry-points."reme.plugins"]
auto-finance = "reme_auto_finance"
```

## 读懂插件清单 {#manifest}

`requires` 只列直接依赖。ReMe 先解析依赖，再导入声明的模块。每个依赖只加载一次，同时加载它的组件、Job 和定时计划。

### 注册实现 {#backends}

插件按需建立 `components/`、`steps/` 和 `tasks/` 存放注册实现，共享数据结构放在 `schema/`。`backends` 只列直接定义注册类的模块。

定义新的组件类型时，在 `components/<类型>/` 下放一个 `base.py` 和至少一个继承该基类的实现。比如 [Skill 目录接口](../../../reme/plugins/context/components/skill_catalog/base.py) 和[本地实现](../../../reme/plugins/context/components/skill_catalog/local.py)。扩展已有类型时，直接继承提供方的基类。

```yaml
requires:
  - context
backends:
  - components.agent
  - components.connector
```

这两个模块名相对 `reme_auto_finance` 解析。每个模块只列一次，模块里的实现类分别用 `@register("name")` 声明。包的 `__init__.py` 可以用 `import` 和 `__all__` 对外提供这些类。注册表只从定义类的模块收集实现。参见[完整 Step 示例](./job_step.md#step)。

创建或恢复运行计划时，框架会从 [`config.assembly.BACKENDS`](../../../app/src/config/assembly.py)、`Application.backends` 和已启用插件的 `backends` 收集实现。框架和插件列出模块路径，应用提供 Python 模块对象。即使框架没有为某个 Step 配置默认 Job，应用也可以在自己的 Job 中引用它。

### 文件放在哪里？ {#layout}

以 [Auto Finance](../../../plugins/auto-finance/src/reme_auto_finance/) 为例，从入口点指向的 Python 包看起。

```text
reme_auto_finance/
├── plugin.yaml
├── components/
│   ├── agent.py
│   ├── agent.yaml
│   └── connector.py
└── sources/
    ├── cls.py
    ├── http.py
    └── …
```

清单注册了助手和采集器。助手从同目录的 YAML 文件读取任务，采集器调用 `sources/` 中的普通 Python 客户端。插件需要为[自定义 Job](./job_step.md) 实现 Step 时再建 `steps/`，需要独立 Task 时再建 `tasks/`。[打包](./testing.md#wheel)时记得包含子包和资源文件。

### 配置实例 {#defaults}

`defaults` 下只允许 `components`、`jobs` 和 `schedules`。以下[清单](../../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml)片段展示定时计划如何调用 Job。Step 用 `refs` 指定依赖实例，组件和 Step 的配置项放入 `settings`。

```yaml
defaults:
  jobs:
    run_auto_finance:
      expose: false
      steps:
        - backend: collect_connector_step
          refs:
            connector: finance_sources
        - backend: run_context_agent_step
          refs:
            context_agent: auto-finance
  schedules:
    record:
      job: run_auto_finance
      cron: "*/5 * * * *"
```

## 在部署时覆盖配置 {#override}

先按[离线练习](./index.md#start)在仓库根目录建好 `finance-demo.yaml`。在旁边保存 `finance-interval.yaml`，只改时间间隔。

```yaml
extends: finance-demo.yaml
schedules:
  record:
    cron: "*/15 * * * *"
```

```bash
reme config check config=finance-interval.yaml
reme config explain config=finance-interval.yaml --path schedules.record.cron
reme config explain config=finance-interval.yaml --path jobs.run_auto_finance.enabled
```

检查两次输出的 `source`。调度周期来自 `finance-interval.yaml`，改为每 15 分钟检查一次。Job 开关来自 `finance-demo.yaml`，仍为 `false`。因此不会启动采集。

## 选择与优先级 {#priority}

`reme start` 读取随包分发的 `default` 预设。`config=finance-demo.yaml` 选择指定的文件。`extends` 路径相对于示例文件解析。独立配置继承 `default` 的通用工具，移除本地采集器和内置记忆助手。只传入 `plugins`、省略 `config=` 时跳过预设。多份 YAML 的插件列表按顺序合并。CLI 中显式传入的 `plugins` 列表替换选择。

部署时可以修改插件 Job 各个 Step 的参数。要替换 Step 的实现或改变执行顺序，请给新 Job 取一个独立的名字。

## 启动错误 {#errors}

在同一个应用里，Job、调度计划、各类后端和各类组件实例分别使用唯一的短名。比如，两个插件都声明了名为 `record` 的调度计划，启动检查就会报错。请在其中一个插件中改名。若只想调整已有计划的执行间隔，像上例一样覆盖 `schedules.record.cron` 即可。

[发现阶段](../../../app/src/plugin/discovery.py)查找安装包入口。[插件管理器](../../../app/src/plugin/manager.py)会在依赖缺失或循环时给出依赖链。[启动计划](../../../app/src/config/compiler.py)检查已注册名称、配置与引用。启动工作进程前可用 `reme config check` 检查所选配置。
