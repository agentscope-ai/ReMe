# 跑通第一个插件

我们用仓库自带的 [Auto Finance](../../../plugins/auto-finance/README.md) 做一次练习。它平时会看新闻和日历，判断哪些变化值得记下来。今天先用测试数据跑一遍，再启动一个服务，亲眼看看插件有没有加载。

**这次不用填模型密钥，也不用拿自己的聊天记录来试。** 安装时需要下载依赖。测试用模拟数据，后面的演示服务会关闭会话采集和定时抓取。

<a id="先跑通一个插件"></a>

如果你只想给现有 Agent 加上查笔记的能力，直接看[接入你的 Agent](../quick_start_agent.md)。下面会在本机安装一个独立的 Python 包，让 ReMe 加载新的助手。

## 1. 先把 ReMe 和插件装在一起 {#install}

打开两个终端，都进入 [ReMe 仓库](https://github.com/agentscope-ai/ReMe)根目录。能看到 `pyproject.toml` 和 `plugins/auto-finance/` 就找对了。下面用 Bash 或 Zsh，Python 需要 3.11 或更新版本。

在终端一建一个独立环境。已有这个仓库的开发环境，可以激活它，跳到最后一条命令。安装和验证会运行包里的代码，请使用可信来源。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core,dev]"
reme plugins install --editable ./plugins/auto-finance
```

第一条安装命令装的是当前仓库里的 ReMe 和开发工具。第二条安装插件和它需要的依赖，包括 `finance-mcp`。`--editable` 让 Python 直接使用这个目录的源码。改了 Python 代码后重启服务即可，改了安装入口要重新安装。

<a id="从包到运行中的-agent"></a>

## 2. 确认当前环境能找到插件 {#verify}

继续在终端一运行。这里的 `reme plugins` 命令都在本机执行，不需要先启动 ReMe 服务。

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

为什么名字一会儿用横线，一会儿用下划线？安装包叫 `reme-auto-finance`，Python 导入用 `reme_auto_finance`。**在 ReMe 命令和配置里选插件，都写 `auto-finance`。** 这三个名字的对应关系写在 [pyproject.toml](../../../plugins/auto-finance/pyproject.toml)。

## 3. 用测试数据跑一次 {#test}

`validate` 不会去收新闻，也不会让助手整理消息。要看看任务真正执行时会发生什么，先跑插件自带的测试。

```bash
python -m pytest plugins/auto-finance/tests -q
```

最后看到 `passed`，且没有失败项，就可以继续。想看一个具体例子，打开[测试文件](../../../plugins/auto-finance/tests/test_auto_finance.py)，搜索下面的函数名。

- `test_one_failed_feed_does_not_block_the_other` 模拟一个来源出错，检查其他来源的消息还能不能进来。
- `test_same_source_revision_is_new_but_same_version_is_consumed_once` 检查重复收到同一版消息时只处理一次，原内容有修订时还能继续处理。

<a id="声明和覆盖配置"></a>

## 4. 让服务加载插件 {#start}

在仓库根目录新建 `finance-demo.yaml`，把下面的内容保存进去。这份文件只用来练习。它选中插件，但先关掉两项聊天日志采集任务和一项金融定时任务。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
  run_auto_finance: {enabled: false}
```

终端一先看 `auto-finance` 这一行的 `ENABLED` 是否为 `yes`，再启动服务。第一次请选空工作区，避免处理旧工作区里还在排队的消息。已有其他服务占用默认端口时，先看[如何换端口](../troubleshooting.md#connection)。

```bash
reme plugins list --config finance-demo.yaml
reme start config=finance-demo.yaml workspace_dir=.reme-shell-demo/finance
```

保持服务运行。在终端二进入同一个开发环境，检查服务和助手。

```bash
source .venv/bin/activate
reme health_check
reme manage_agent action=list agent_name=auto-finance
reme manage_agent action=get_task agent_name=auto-finance
```

第一条 ReMe 命令应返回 `healthy`。新工作区里的助手状态通常如下。最后一条命令会显示助手的任务说明，你可以看看它在什么情况下应该发提醒。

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

**为什么 `enabled` 是 `true`，却没在运行？** `enabled` 说的是助手可以接活，`running` 说的是它此刻有没有在干活。我们把负责定时派活的 `run_auto_finance` 关了，所以这里看到空闲正是预期结果。

还有一个开关在 `reme plugins list --config finance-demo.yaml` 里。这里的 `ENABLED=yes` 只说明配置选中了插件。它和助手能否工作、定时任务是否启动，是三个独立的问题。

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

**明明装过，为什么还提示 `not installed`？** 在报错的那个终端检查路径。使用上面的虚拟环境时，前两个路径都应指向同一个 `.venv/bin`。

```bash
command -v python
command -v reme
python -m pip show reme-auto-finance
```

**为什么校验目录成功，按名字校验却失败？** `reme plugins validate ./plugins/auto-finance` 可以直接读源码，检查完不会替你安装。按插件名校验时，要能在当前环境里找到安装入口。见[两种校验方式](../../../reme/plugin/validation.py)。

**配置里是 `yes`，服务却找不到助手？** `list --config` 只检查你交给它的那份配置。核对启动服务时用了哪个文件和端口，改过配置要重启。若 `manage_agent` 命令本身不可用，检查[服务权限](../runtime.md)。只提供存储的插件不会出现在助手列表里。

接下来读[插件清单与配置](./manifest.md)，弄清这三项开关为什么能单独改。要访问真实数据源和模型，请按 [Auto Finance](../../../plugins/auto-finance/README.md) 配置，并先确认允许处理的会话范围。
