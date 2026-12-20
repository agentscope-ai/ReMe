# 选择一条贡献路径

| 你想解决的问题 | 从这里开始 | 可以复用什么 |
| --- | --- | --- |
| 让 ReMe 读懂一种新的 Agent 日志 | [Harness Connector](./harness_connector.md) | 收件箱、会话概览、项目记忆 |
| 把财经、研究或业务事件整理成可用记忆 | [领域 Context Agent](./domain_context_agent.md) | 工具、文件系统、调度、提醒 |
| 只想让现有 Agent 访问 ReMe | [Skill + CLI](../integration.md) | 无需开发插件 |

![扩展数据源或处理领域事件](../../figure/reme5/plugins.svg)

## 安装一个可信的示例

在仓库根目录，用独立的 Python 3.11+ 环境和 Rust 工具链执行。插件校验会导入声明的 Python 后端，只运行你信任的代码。

Finance Watch 需要 `finance-mcp>=0.2.2,<0.3`。如果包源还没有匹配版本，请先准备同级目录 `../finance-mcp` 下的对应源码，并在下面的安装命令末尾加上 `-e ../finance-mcp`。

```bash
python -m pip install ./rust -e ".[dev,core]" -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
reme plugins list
reme plugins show finance-watch
python -m pytest plugins/finance-watch/tests -q
```

安装让 ReMe 能发现插件。启用时还需要把 `finance-watch` 加到宿主配置的 `plugins` 列表并重启。按 [Finance Watch](./finance-watch.md) 核对模型和数据源后再运行。要停用，先从列表中移除并重启，再根据需要执行 `reme plugins uninstall finance-watch`。

## 包结构

`pyproject.toml` 的 `[project.entry-points."reme.plugins"]` 将插件名映射到 Python 包。将 `plugin.yaml` 列入包数据。用 `backends` 注册实现，用 `application_defaults` 声明组件和 Job。注册只对启用插件的应用生效。
