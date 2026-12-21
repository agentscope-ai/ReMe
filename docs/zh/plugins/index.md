# 插件开发指南

| 你想解决的问题 | 从这里开始 | 可以复用什么 |
| --- | --- | --- |
| 让 ReMe 读懂一种新的 Agent 日志 | [Harness Connector](./harness_connector.md) | 收件箱、会话概览、项目记忆 |
| 把财经、研究或业务事件整理成可用记忆 | [领域 Context Agent](./domain_context_agent.md) | 工具、文件系统、调度、提醒 |
| 只想让现有 Agent 访问 ReMe | [Skill + CLI](../integration.md) | 无需开发插件 |

![扩展数据源或处理领域事件](../../figure/reme5/plugins.svg)

## 先跑通一个插件

在仓库根目录使用独立的 Python 3.11+ 环境。安装会执行构建代码，校验会导入插件后端，请只使用可信的包。Auto Finance 会自动安装已发布的 `finance-mcp>=0.2.2,<0.3`。

```bash
python -m pip install -e ".[core,dev]"
reme plugins install --editable ./plugins/auto-finance
reme plugins validate auto-finance
reme plugins show auto-finance
python -m pytest plugins/auto-finance/tests -q
```

`show` 应列出入口 `reme_auto_finance` 和默认 Job `run_auto_finance`。测试使用模拟数据。正式启动前，请按 [Auto Finance 指南](./auto-finance.md) 配置模型和会话来源。默认预设会读取本机的 Codex 和 Claude 会话。

在第一个终端启动服务。插件安装后默认关闭，需要在启动时选择。

```bash
reme start 'plugins=["auto-finance"]'
```

在第二个终端执行 `reme manage_agent action=list`，应看到 `auto-finance` 和三个内置 Agent。只有声明了 Context Agent 的插件才会出现在这份列表中。

## 从包到运行中的 Agent

| 检查对象 | 命令 | 可以确认什么 |
| --- | --- | --- |
| 本地源码 | `reme plugins validate ./plugins/auto-finance` | 清单、后端导入、注册和默认预设下的配置校验 |
| 当前 Python 环境 | `reme plugins list` | 哪些插件已安装，分别由哪个发行包提供 |
| 插件清单 | `reme plugins show auto-finance --json` | 入口、后端和默认 Job |
| 指定的配置文件 | `reme plugins list --config finance.yaml` | 已安装的插件中，哪些被这个文件选中 |
| 正在运行的服务 | `reme manage_agent action=list agent_name=auto-finance` | Agent 是否已加载、启用、运行或有积压 |

`reme plugins` 命令只在本地运行。`validate` 不启动定时任务，`list --config` 也看不到另一个进程的启动参数。

### 声明和覆盖配置

1. 在 `pyproject.toml` 的 `[project.entry-points."reme.plugins"]` 下，把入口名 `auto-finance` 映射到 Python 包 `reme_auto_finance`。发行包名是 `reme-auto-finance`。入口指向包，后端类写在包内的 `plugin.yaml`，记得把 YAML 文件一起打包。
2. `backends` 将后端名映射到 `模块:类`。注册只对当前应用生效。同一组件类型的同名后端发生冲突时，换用独立的名称。
3. `application_defaults` 提供组件和 Job 的默认配置。多个插件按 `plugins` 顺序合并，后面的默认值覆盖前面的同名设置。宿主配置优先于插件默认值，启动参数优先于配置文件。映射通常按键合并，列表整体替换。

例如，将以下内容保存为 `finance.yaml`，让这个工作区每十分钟处理一次。已有其他插件时保留原有条目。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  run_auto_finance:
    cron: "*/10 * * * *"
```

用 `reme plugins list --config finance.yaml` 检查选择，停止原服务后用 `reme start config=finance.yaml` 启动。只想暂停 Agent 时执行 `reme manage_agent action=disable agent_name=auto-finance`，恢复用 `action=enable`。要卸载，先移除启动参数或配置中的插件名并重启，再执行 `reme plugins uninstall auto-finance`。卸载会移除提供该入口的整个 Python 发行包。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 本地校验通过，启动提示插件未安装 | 用同一环境的 `reme plugins list` 检查入口。用目录校验不会安装插件 |
| 源码可以运行，安装 wheel 后找不到清单或默认任务 | 在仓库外执行 `reme plugins validate auto-finance` 并用 `get_task` 核对任务。检查 `package-data` 是否包含清单和模板 |
| 配置显示启用，服务看不到 Agent | 确认服务已重启、连接的是正确端口、启动参数保留了插件，并检查 `service.jobs` 是否允许 `manage_agent`。管理操作需要完整工作区权限 |
| 只想增加新的会话来源 | 按 [Harness 教程](./harness_connector.md) 配置投递目标。领域 Agent 的自动发现与会话投递相互独立 |
