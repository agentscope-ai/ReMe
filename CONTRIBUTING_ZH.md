# 参与 ReMe 开发

[English](CONTRIBUTING.md) · 简体中文

从一个别人能复现的例子开始。文档改动可以直接跳到[文档验证](#文档验证)。

| 你想做什么 | 从这里开始 |
| --- | --- |
| 反馈问题或提出需求 | 先[搜索已有讨论](https://github.com/agentscope-ai/ReMe/issues)，再[提交 Issue](https://github.com/agentscope-ai/ReMe/issues/new/choose)。附上命令、最小配置、预期结果、实际结果和运行环境。提出新功能时，给出一个使用示例。 |
| 改进文档 | 在空工作区走一遍[快速开始](docs/zh/quick_start.md)，补齐第一个无法复现的步骤，写出预期结果。 |

想扩展 ReMe，先按[开发者导览](docs/zh/developers.md#extensions)选择会话、领域助手、存储或命令示例。只想让现有助手读写笔记，直接[接入 Skill 和 CLI](docs/zh/integration.md)。

## 准备开发环境

Fork [ReMe](https://github.com/agentscope-ai/ReMe)，克隆自己的仓库，从最新的 `main` 创建分支。在仓库根目录使用 Python 3.11+。示例适用于 Bash 和 Zsh。

```bash
pip install -e ".[core,dev]"
pip check
```

根项目构建 `reme-ai`。[应用框架](app/README_ZH.md)有自己的版本和[发布工作流](.github/workflows/release-app.yml)。手动运行只检查安装包，推送与版本一致的 `app-vX.Y.Z` 标签才会发布。

ReMe、CI 和 Docker 均按 [pyproject.toml](pyproject.toml) 锁定的版本安装已发布的 `reme-app`。ReMe 需要新接口时，先发布框架。修改框架时，请在独立环境中按[框架开发指南](app/README_ZH.md#本地开发)测试。

安装时会使用 [pyproject.toml](pyproject.toml) 指定的已发布版本 `reme-engine`，开发 Python 功能无需本地编译 Rust。修改引擎本身时，请参考 [Rust 开发指南](engine/README_ZH.md)和[引擎检查流程](.github/workflows/_build-engine.yml)。

### 不接模型，先跑通一次读写

在第一个终端启动文件服务。请选择新的工作区。`file-system` 插件不采集个人会话。直接运行 `reme start` 会选择 `default`，可能读取本机的 Codex 和 Claude 日志。

```bash
reme start 'plugins=["file-system"]' workspace.root=.reme-shell-demo/contributing
```

在终端二进入同一仓库，执行以下命令。

```bash
reme health_check
reme shell cmd="mkdir -p remefs://project/demo"
reme shell cmd="set -C && echo hello > remefs://project/demo/note.md"
reme shell cmd="cat remefs://project/demo/note.md"
```

看到 `ready=true` 和 `hello` 后，在终端一按 Ctrl+C 停止服务。

## 找到代码和相关测试

跟着上面的 `cat` 看一次调用。[文件系统插件清单](reme/plugins/file_system/plugin.yaml)把 `shell` 交给 `fs_shell_step`。[ShellStep](reme/plugins/file_system/steps/execution.py)确定可访问的路径，[FileSystem](reme/plugins/file_system/components/file_system/service.py)通过存储后端读取笔记。[默认预设](reme/builtin/config/default.yaml)继承这条命令。

| 改动方向 | 代码入口 | 怎么验证 |
| --- | --- | --- |
| 通用 CLI、HTTP、WebSocket、MCP 或 Job 执行 | [应用框架](app/src/) | 在[框架测试](app/tests/unit/)中用空插件列表验证。框架、版本与测试独立维护在 `app/`。 |
| ReMe 预设、文件传输或结果呈现 | [ReMe 应用](reme/core/application/host.py)和[协议适配](reme/core/services/) | 在 [test_file_system.py](tests/unit/test_file_system.py) 比较 HTTP 与 MCP 的访问权限。在 [test_agent_events.py](app/tests/unit/test_agent_events.py) 检查错误报告和结束事件。 |
| 存储与文件操作 | [Storage 接口](reme/plugins/file_system/components/storage/base.py)、`reme/plugins/file_system/steps/` | 模拟读取后被别人修改的文件，再尝试提交补丁，再访问未授权路径，确认原文件保持不变。 |
| Shell 和 Python | [Shell 指南](docs/zh/shell.md)、[Python 指南](docs/zh/python.md) | 在 [test_shell_batching.py](tests/unit/test_shell_batching.py) 验证 Local 和 SQLite 的管道能否提前结束。检查嵌套 Python 调用是否保留上层限制。 参照 [Linux 命令测试](tests/unit/test_shell_linux.py) 检查输出、退出码和文件内容。 |
| [记忆检索](docs/zh/memory_search.md) | `reme/plugins/file_system/components/index/` | 用两篇笔记复现漏检。重启、重建索引后再核对原文和行号。工作区文件是事实来源。 |
| 性能评测 | [Shell 用例](benchmark/performance/shell/cases.py)、[已发布的实测结果](benchmark/performance/README_ZH.md) | 先对照 Bash、Local 和 SQLite 的输出、退出码及文件变化，再报告环境、重复次数、中位数和 P95。 |

先跑与改动直接相关的测试。这个用例通过 HTTP 写入文件，再用 MCP 读回同一份内容。

```bash
python -m pytest tests/unit/test_file_system.py::test_http_and_mcp_share_workspace -q
```

## 怎么写一个能复现问题的测试？

假设有人反馈“重启后，同一句回答记了两次”。先去掉无关的真实对话，只留下一个问题和一条回答，给两条消息各取一个固定编号。参考[会话采集测试](tests/unit/test_harness_watchers.py)和[收件箱测试](tests/unit/test_harness_inbox.py)。

1. 用 `tmp_path` 建临时工作区，写入 `m1` 和 `m2`，采集一次，检查两个编号各出现一次。
2. 保留工作区，重新启动，再读同一份日志。检查编号和顺序，不能只看“命令成功”。
3. 再追加一个问题和回答，确认新内容还能进来。这样就能发现“停止采集也能通过去重测试”的漏洞。

先确认测试能在修复前重现问题。修好后，先跑这个用例，再跑同一组。需要能直接执行的日志样本，可以用[新 Harness 示例](docs/zh/plugins/harness_connector.md#resume)。

## 控制测试耗时

- 在负责该行为的最小单元覆盖输入组合。例如，交给解码器测试各种损坏的 JSON，每种采集器保留有代表性的恢复场景。只有存储后端会影响结果时，才跨后端重复同一场景。
- 如果只有持久化数据发生变化，关闭应用后，用 [native_cases.py](tests/unit/native_cases.py) 提供的 `async with restart(app) as app` 从同一份配置创建全新组件。涉及配置、环境变量或插件发现的变化时，重新加载配置。进程重启测试仍使用独立进程，每个测试使用独立工作区。
- 改动前后都带上 `--durations=20` 跑受影响的测试组，同时比较单条用例和整组耗时。在 PR 中说明明显增长的原因，避免把依赖机器速度的耗时写进断言。[wheel 验证](.github/workflows/ci-python.yml)聚焦安装包资源和公共入口。

## 贡献插件

按[插件开发指南](docs/zh/plugins/index.md)注册和配置插件，只安装和校验可信代码。在独立工作区用模拟数据测试。改过入口、清单或任务模板后，在仓库外[安装并验证 wheel](docs/zh/plugins/testing.md)，检查包里是否包含所需的 YAML。

### 领域 Context Agent

先准备一份已有笔记和一条新事件。例如，研究团队引用的论文发布了修订版。Connector 负责采集证据，领域任务决定如何更新记忆、何时打扰用户。

| 模拟输入 | 预期行为 |
| --- | --- |
| 没有新版本 | 保留原笔记，不发提醒。 |
| 修订只澄清了实验参数 | 更新笔记，标明来源和版本，不发提醒。 |
| 修订推翻了项目正在引用的结论 | 更新结论，发送一条带依据的提醒。 |
| 提醒已提交，但在确认本批消息前中断 | 重试同一批输入，确认最终只有一条提醒。 |

[Auto Finance 清单](plugins/auto-finance/src/reme_auto_finance/plugin.yaml) 通过 `refs.recipient` 指定接收消息的助手。助手自己创建收件箱，用 `settings.inbox` 设置批次参数。通过 `extends: default` 引入的 `manage_agent` 会列出已加载的后台助手。可参考[插件测试](plugins/auto-finance/tests/test_auto_finance.py)核对未确认消息和重试结果。

开始真实采集前，先[安装示例插件](docs/zh/plugins/index.md#install)并完成[离线测试](docs/zh/plugins/testing.md#tests)。

### Harness Connector

对照 [Codex](reme/plugins/context/components/connector/harness/codex.py) 和 [Claude Code](reme/plugins/context/components/connector/harness/claude_code.py) 的解析器，用前面的重启用例验证去重。再模拟写入失败，检查恢复、脱敏和权限。核对 `refs.recipients` 指定的各个助手是否收到了消息。

```bash
python -m pytest tests/unit/test_harness_watchers.py tests/unit/test_harness_inbox.py -q
```

## 文档验证

直接修改对应的源文件。`github-pages/.generated/` 和 `github-pages/dist/` 会在构建时重新生成。

| 页面 | 源文件 |
| --- | --- |
| 指南和教程 | `docs/zh/` 和 `docs/en/` 下的对应文件 |
| 项目概览和贡献指南 | `README_ZH.md`、`README.md`、`CONTRIBUTING_ZH.md` 和 `CONTRIBUTING.md` |
| Auto Finance | 中文用 `plugins/auto-finance/README.md`，英文用 `docs/en/plugins/auto-finance.md` |
| Shell 性能评测 | `benchmark/performance/README_ZH.md` 和 `benchmark/performance/README.md` |
| 智能体与工具 | [Python 导出脚本](github-pages/scripts/reference.py)读取内置模板和工具参数，[站点渲染脚本](github-pages/scripts/agent-reference.mjs)负责排版。 |
| Job 和 Skill 参考 | `app/src/builtin/`、`reme/plugins/`、`reme/builtin/config/` 和 `reme/builtin/skills/` |

按[站点指南](github-pages/README.md#validate-and-publish)安装依赖，依次完成测试、构建和预览。另开一个空工作区运行示例，核对输出。

## 提交 Pull Request

回到仓库根目录，根据改动范围选择检查项。修改 Python 代码时运行下面的完整测试。单独执行 `pytest` 默认只跑 `tests/unit`，插件测试另行运行。若已构建 Docker 镜像，使用 `python tests/docker/smoke_image.py --image reme:smoke` 检查，把镜像标签换成实际值。

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short --durations=20
pre-commit run --all-files
git diff --check
```

改动 Shell 时，各平台先跑[离线单测](tests/unit/test_shell_linux.py)。[GNU/Linux 工作流](.github/workflows/ci-shell.yml)会在 Ubuntu 24.04 和 Python 3.11 上单独跑[实时对照](tests/linux/test_shell.py)。
本地复现时，按工作流安装命令行工具，再运行 `python -m pytest tests/linux -q --tb=short`。
在 [cases.txt](tests/linux/cases.txt) 中每行加一条 Bash 脚本，用 `@` 表示测试项目。每条脚本都在全新的 Bash、Local 和 SQLite 工作区运行，比较退出码、标准输出、是否有标准错误，以及执行后的目录和文件内容。
已知差异放在 `DIFFERENCES` 中，分别写明两边的预期结果。行为一致后，把脚本移回直接对照组。

将工作分支推送到自己的 Fork，向 `agentscope-ai/ReMe` 的 `main` 分支发起 Pull Request。按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)说明以下内容。

- **用户能看到什么变化？** 给出改动前后的最小示例，关联已有 Issue。修改命令时，同步更新受影响的预设、Skill 和示例。
- **如何验证？** 列出运行过的命令、结果和跳过的检查。修复缺陷时，附上能复现原问题的回归测试。
- **已有工作区会受什么影响？** 说明命令、配置、权限或工作区文件的变化，以及用户需要采取的操作。

提交前用 `git diff --cached` 检查暂存内容。提交、日志和截图中都不要包含密钥、个人路径、真实会话、私有笔记和构建产物。
