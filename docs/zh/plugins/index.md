# 跑通第一个插件

用 [Auto Finance](../../../plugins/auto-finance/README.md) 验证三个结果。安装后能发现插件，加载后能读到默认任务，停用轮询后助手仍在列表中。离线练习无需获取行情或调用模型。

## 安装插件 {#install}

在独立的 Python 3.11+ 环境中，从仓库根目录安装你信任的包。

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
```

## 确认当前环境能找到插件 {#verify}

```bash
reme plugin list
reme plugin list name=auto-finance
```

[清单](./manifest.md)只直接依赖 `context`。`selected` 表示当前配置是否直接选择了该插件。即使 `selected=false`，插件仍可能作为依赖被加载。对同一份配置执行 `reme config explain` 可以查看最终的运行计划。

## 测试离线样本 {#test}

连接真实数据源前，先运行[离线测试](./testing.md#tests)，检查消息更正、投递重试和去重。

## 启动带插件的服务 {#start}

在仓库 README 旁保存 `finance-demo.yaml`。它继承[独立配置](../../../plugins/auto-finance/finance.yaml)，再关闭财经轮询。只有财经助手可供管理，本地会话和截图采集保持关闭。请用全新工作区进行离线验证。

```yaml
extends: plugins/auto-finance/finance.yaml
jobs:
  run_auto_finance:
    enabled: false
```

```bash
reme config check config=finance-demo.yaml
reme config explain config=finance-demo.yaml
reme start config=finance-demo.yaml workspace.root=.reme-shell-demo/finance
```

在另一个终端检查实际加载的助手，查看默认任务。

```bash
reme health_check
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
```

助手本身可以处于启用状态，即使采集 Job 已关闭。各项设置的归属见[插件清单](./manifest.md)。

## 停止与卸载 {#stop}

按 Ctrl+C 停服。用 `reme start 'plugins=["file-system"]'` 启动纯文件服务即可停用 Auto Finance。要从当前环境移除安装包，运行 `python -m pip uninstall reme-auto-finance`。工作区文件会保留。

## 排查问题 {#troubleshooting}

用 `python -m pip show reme-auto-finance` 确认安装位置。找不到入口时检查[安装包](./testing.md#wheel)。遇到启动错误时，根据错误中的依赖链排查[插件清单](./manifest.md#errors)。
