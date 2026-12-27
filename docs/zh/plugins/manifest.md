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

按需建立 `components/`、`steps/` 和 `tasks/` 存放注册实现。组件基类与各后端放在一起，单个后端的私有代码跟随后端。`backends` 只列直接定义注册类的模块。

```yaml
requires:
  - context-agent
backends:
  - components.agent
  - components.connector
```

这两个模块名相对 `reme_auto_finance` 解析。每个模块只列一次，模块里的实现类分别用 `@register("name")` 声明。包的 `__init__.py` 可以用 `import` 和 `__all__` 对外提供这些类。注册表只从定义类的模块收集实现。参见[完整 Step 示例](./job_step.md#step)。

创建或恢复运行计划时，框架会从 [`builtin.backends`](../../../reme/app/builtin/manifest.py)、`Application.backends` 和已启用插件的 `backends` 收集实现。框架和插件列出模块路径，应用提供 Python 模块对象。即使框架没有为某个 Step 配置默认 Job，应用也可以在自己的 Job 中引用它。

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

保存为 `finance-demo.yaml`。检查定时计划时关闭采集，确保离线。

```yaml
plugins:
  - auto-finance
jobs:
  auto-finance.run_auto_finance:
    enabled: false
schedules:
  auto-finance.record:
    cron: "*/15 * * * *"
```

```bash
reme config check config=finance-demo.yaml
reme config explain config=finance-demo.yaml --path schedules.auto-finance.record.cron
```

## 选择与优先级 {#priority}

`reme start` 读取随包分发的 `default` 预设。`config=finance-demo.yaml` 选择指定的文件。要包含默认插件，可在文件里写 `extends: default`，或传入 `config=default,finance-demo.yaml`。多份 YAML 的插件列表按顺序合并。CLI 中显式传入的 `plugins` 列表替换选择。重名时用 `auto-finance.record` 这样的全名。

## 启动错误 {#errors}

[发现阶段](../../../reme/app/plugin/discovery.py)查找安装包入口。[插件管理器](../../../reme/app/plugin/manager.py)会在依赖缺失或循环时给出依赖链。[启动计划](../../../reme/app/config/plan.py)检查已注册名称、配置与引用。启动工作进程前可用 `reme config check` 检查所选配置。
