# 跑通第一个插件

用仓库自带的 [Auto Finance](../../../plugins/auto-finance/README.md) 验证从安装到加载的全过程。测试使用模拟数据，演示配置关闭会话采集和定时抓取。安装依赖需要联网，练习无需模型密钥。

<a id="先跑通一个插件"></a>

只想让助手读写笔记时，见[接入你的 Agent](../quick_start_agent.md)。

## 1. 安装插件 {#install}

按[开发者导览](../developers.md#next)准备好 ReMe 环境。在仓库根目录打开两个终端，先在终端一安装插件。

```bash
reme plugins install --editable ./plugins/auto-finance
```

这会安装 `finance-mcp` 等依赖。`--editable` 让插件直接使用本地源码。改代码后重启服务，改安装入口后重新安装。

<a id="从包到运行中的-agent"></a>

## 2. 确认当前环境能找到插件 {#verify}

以下命令在本机执行，无需启动服务。

```bash
reme plugins list
reme plugins show auto-finance
reme plugins validate auto-finance
```

| 命令 | 看哪一项 | 说明什么 |
| --- | --- | --- |
| `list` | `PLUGIN` 列有 `auto-finance` | 当前环境找到了插件入口 |
| `show` | `Entry point` 是 `reme_auto_finance`，`Default jobs` 里有 `run_auto_finance` | 能读到包和清单，知道它声明了哪些任务 |
| `validate` | `Valid ReMe plugin: auto-finance` | 可以导入插件声明的类，并通过默认配置检查 |

命令和配置都用入口名 `auto-finance`。包名和导入名的区别见[插件清单](./manifest.md#entry)。

## 3. 用测试数据跑一次 {#test}

运行[插件测试](../../../plugins/auto-finance/tests/test_auto_finance.py)，验证单个来源失败时其他来源仍可用，同一版本只消费一次，修订后仍能处理。

```bash
python -m pytest plugins/auto-finance/tests -q
```

<a id="声明和覆盖配置"></a>

## 4. 让服务加载插件 {#start}

在仓库根目录创建 `finance-demo.yaml`，加载插件，关闭会话采集和金融定时任务。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance: {enabled: false}
```

终端一检查 `auto-finance` 的 `ENABLED` 为 `yes`。启动时使用空工作区，避免消费已有消息。端口冲突时[更换端口](../troubleshooting.md#connection)。

```bash
reme plugins list --config finance-demo.yaml
reme start config=finance-demo.yaml workspace_dir=.reme-shell-demo/finance
```

保持服务运行，在终端二检查服务、助手和任务模板。

```bash
reme health_check
reme manage_agent action=list agent_name=auto-finance
reme manage_agent action=get_task agent_name=auto-finance
```

CLI 找到本机服务后，使用内置 HTTP 或 MCP 客户端只需在服务端安装助手插件。`reme list`、`reme upload` 和 `reme download` 也一样。自定义客户端需要在 CLI 环境安装相应的客户端插件。`reme plugins list` 列出的始终是当前环境安装的插件。

健康检查应返回 `healthy`。新工作区的助手状态如下。

```json
[
  {
    "agent_name": "auto-finance",
    "enabled": true,
    "running": false,
    "has_pending": false
  }
]
```

`ENABLED=yes` 表示配置选中了插件。`enabled=true` 表示助手已启用。`run_auto_finance.enabled=false` 让定时任务保持关闭，所以助手可以是空闲的。

## 5. 练习结束，怎么停？ {#stop}

只做这次练习，在终端一按 Ctrl+C，等服务退出就行。下次想继续，沿用刚才的配置和工作区。

| 你想做什么 | 怎么操作 |
| --- | --- |
| 暂停助手，其他助手继续工作 | 服务运行时用 `reme manage_agent action=disable agent_name=auto-finance`。会取消当前运行，恢复用 `action=enable`。恢复助手不会改变 YAML 里关闭的定时任务。 |
| 下次启动不再加载 | 从配置和启动参数里移除插件名，也删掉只属于它的 `jobs.run_auto_finance` 配置，再重启服务。 |
| 从本机卸载 | 先取消加载，再运行 `reme plugins uninstall auto-finance`。它会卸载提供入口的 Python 包，先看清确认提示。 |

卸载不会帮你清理工作区里的记忆。要换机器或整理数据，先看[备份与恢复](../backup.md)。

<a id="常见问题"></a>

## 常见问题 {#troubleshooting}

**明明装过，为什么还提示 `not installed`？** 在报错的终端确认 `python`、`pip` 和 `reme` 来自同一环境。

```bash
command -v python pip reme
pip show reme-auto-finance
```

**为什么校验目录成功，按名字校验却失败？** `reme plugins validate ./plugins/auto-finance` 可以直接读源码，检查完不会替你安装。按插件名校验时，要能在当前环境里找到安装入口。见[两种校验方式](../../../reme/plugin/validation.py)。

**配置里是 `yes`，服务却找不到助手？** `list --config` 只检查你交给它的那份配置。核对启动服务时用了哪个文件和端口，改过配置要重启。若 `manage_agent` 命令本身不可用，检查[服务权限](../runtime.md)。只提供存储的插件不会出现在助手列表里。

接下来读[插件清单与配置](./manifest.md)，弄清这三项开关为什么能单独改。要访问真实数据源和模型，请按 [Auto Finance](../../../plugins/auto-finance/README.md) 配置，并先确认允许处理的会话范围。
