# 参与 ReMe 开发

[English](CONTRIBUTING.md) · 简体中文

从一个别人能复现的例子开始。一条能暴露问题的测试、一处命令修正，或两条能说明日志格式的模拟消息，都可以成为第一次贡献。

| 你想做什么 | 从这里开始 |
| --- | --- |
| 反馈问题或提出需求 | 先[搜索已有讨论](https://github.com/agentscope-ai/ReMe/issues)，再[提交 Issue](https://github.com/agentscope-ai/ReMe/issues/new/choose)。附上命令、最小配置、预期结果、实际结果和运行环境。提出新功能时，给出一个使用示例。 |
| 改进文档 | 在空工作区走一遍[快速开始](docs/zh/quick_start.md)，补齐第一个无法复现的步骤，写出预期结果。 |
| 长期跟踪某个领域的变化 | 开发[领域 Context Agent](docs/zh/plugins/domain_context_agent.md)，决定新证据何时值得记笔记、何时需要提醒。 |
| 接入其他编码助手的会话 | 实现 [Harness Connector](docs/zh/plugins/harness_connector.md)，先用一小段模拟日志验证。 |
| 让现有 Agent 访问笔记 | 按 [Skill 和 CLI 接入指南](docs/zh/integration.md)操作即可，无需开发插件。 |

如果你已经有明确的改动方向，可以直接从[给多个客户端加一条命令](docs/zh/plugins/job_step.md)或[接入存储后端](docs/zh/plugins/storage_backend.md)开始。还不确定要改哪一层，先看[开发者导览](docs/zh/developers.md#extensions)。

## 准备开发环境

先在 GitHub 上 Fork [ReMe](https://github.com/agentscope-ai/ReMe)，把自己的仓库克隆到本地，再从最新的 `main` 创建工作分支。以下命令默认在仓库根目录执行。只修改文档时，可以直接看[文档验证](#文档验证)。

使用 Python 3.11 或更高版本。以下示例适用于 Bash 和 Zsh。使用 PowerShell 时，改用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[core,dev]"
python -m pip check
```

安装时会使用 [pyproject.toml](pyproject.toml) 指定的已发布版本 `reme-engine`，开发 Python 功能无需本地编译 Rust。修改引擎本身时，请参考 [Rust 开发指南](rust/README_ZH.md)和[引擎检查流程](.github/workflows/_build-engine.yml)。

### 不接模型，先跑通一次读写

在第一个终端启动文件服务。请选择新的工作区。`file_system` 预设不采集个人会话。直接运行 `reme start` 会选择 `default`，可能读取本机的 Codex 和 Claude 日志。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/contributing
```

在第二个终端激活同一个 Python 环境，执行以下命令。

```bash
reme health_check
reme shell cmd="mkdir -p remefs://project/demo"
reme shell cmd="echo hello > remefs://project/demo/note.md"
reme shell cmd="cat remefs://project/demo/note.md"
```

健康检查应显示服务正常，最后一条命令应输出 `hello`。回到第一个终端按 Ctrl+C 停止服务。只想在本地执行一次 Job 时，可以用 `reme start config=file_system job=version workspace_dir=.reme-shell-demo/contributing`，无需启动服务。

## 找到代码和相关测试

沿着一次用户操作阅读[系统架构](docs/zh/architecture.md)。以上面的 `cat` 为例，[文件系统预设](reme/builtin/config/file_system.yaml) 将 `shell` 交给 `fs_shell_step`。[ShellStep](reme/steps/file_system/execution.py) 确定工作区访问范围，再由 [FileSystem](reme/components/file_system/service.py) 使用存储后端。[默认预设](reme/builtin/config/default.yaml) 还会覆盖 Shell 的 Step 配置，修改时一起核对。

实现指南包括[服务与权限](docs/zh/runtime.md)、[虚拟 Shell 与管道](docs/zh/shell_engine.md)、[四类索引](docs/zh/memory_search.md#indexes)和[新增存储后端](docs/zh/plugins/storage_backend.md)。

| 改动方向 | 代码入口 | 怎么验证 |
| --- | --- | --- |
| CLI、HTTP、MCP 或 Job | `reme/services/`、`reme/jobs/`、`reme/core/` | 在 [test_file_system.py](tests/unit/test_file_system.py) 比较 HTTP 与 MCP 的访问权限。在 [test_stream_response.py](tests/unit/test_stream_response.py) 检查错误报告和结束事件。 |
| 存储与文件操作 | [Storage 接口](reme/components/storage/base.py)、`reme/steps/file_system/` | 尝试用旧版本覆盖文件，再访问未授权路径，确认原文件保持不变。 |
| Shell 和 Python | [Shell 指南](docs/zh/shell.md)、[Python 指南](docs/zh/python.md) | 在 [test_shell_batching.py](tests/unit/test_shell_batching.py) 验证 Local 和 SQLite 的管道能否提前结束。检查嵌套 Python 调用是否保留上层限制。 |
| [记忆检索](docs/zh/memory_search.md) | `reme/components/index/` | 用两篇笔记复现漏检。重启、重建索引后再核对原文和行号。工作区文件是事实来源。 |
| 性能评测 | [Shell 用例](benchmark/performance/shell/cases.py)、[已发布的实测结果](benchmark/performance/README_ZH.md) | 先对照 Bash、Local 和 SQLite 的输出、退出码及文件变化，再报告环境、重复次数、中位数和 P95。 |

先运行与改动直接相关的测试。例如，下面的用例通过 HTTP 写入文件，再通过 MCP 读取。

```bash
python -m pytest tests/unit/test_file_system.py::test_http_and_mcp_share_workspace -q
```

## 怎么写一个能复现问题的测试？

假设有人反馈“重启后，同一句回答记了两次”。先去掉无关的真实对话，只留下一个问题和一条回答，给两条消息各取一个固定编号。参考[会话采集测试](tests/unit/test_harness_watchers.py)和[收件箱测试](tests/unit/test_harness_inbox.py)。

1. 用 `tmp_path` 建临时工作区，写入 `m1` 和 `m2`，采集一次，检查两个编号各出现一次。
2. 保留工作区，重新启动，再读同一份日志。检查编号和顺序，不能只看“命令成功”。
3. 再追加一个问题和回答，确认新内容还能进来。这样就能发现“停止采集也能通过去重测试”的漏洞。

先确认测试能在修复前重现问题。修好后，先跑这个用例，再跑同一组。需要能直接执行的日志样本，可以用[新 Harness 示例](docs/zh/plugins/harness_connector.md#resume)。

## 贡献插件

注册和配置方式见[插件开发指南](docs/zh/plugins/index.md)。测试时使用独立工作区，用模拟数据替代外部服务。只安装和校验可信代码。

如果改了插件入口、清单或任务模板，请按[插件测试与打包](docs/zh/plugins/testing.md)在仓库外安装一次 wheel。开发环境能读到源码目录里的 YAML，用户安装的包里也得有它。

### 领域 Context Agent

先准备一份已有笔记和一条新事件。例如，研究团队引用的论文发布了修订版。Connector 负责采集证据，领域任务决定如何更新记忆、何时打扰用户。

| 模拟输入 | 预期行为 |
| --- | --- |
| 没有新版本 | 保留原笔记，不发提醒。 |
| 修订只澄清了实验参数 | 更新笔记，标明来源和版本，不发提醒。 |
| 修订推翻了项目正在引用的结论 | 更新结论，发送一条带依据的提醒。 |
| 提醒已提交，但在确认本批消息前中断 | 重试同一批输入，确认最终只有一条提醒。 |

[Auto Finance 清单](plugins/auto-finance/src/reme_auto_finance/plugin.yaml) 将 Agent 与同名收件箱配对。默认预设的 `manage_agent` 会自动发现已加载的 Agent。可参考[插件测试](plugins/auto-finance/tests/test_auto_finance.py)核对未确认消息和重试结果。

```bash
python -m pip install -e ./plugins/auto-finance
reme plugins validate auto-finance
python -m pytest plugins/auto-finance/tests -q --tb=short
```

### Harness Connector

对照 [Codex](reme/components/connector/harness/codex.py) 和 [Claude Code](reme/components/connector/harness/claude_code.py) 的解析器。用 `start_at: beginning` 回放两轮模拟会话，追加第三轮，再重启并轮询。每轮都应只出现一次。模拟写入失败，再检查恢复、脱敏、授权读取、[上下文查询](docs/zh/context.md)和资源清理。Connector 上的 `agent_names` 决定会话发给哪些收件箱。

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
| Job 和 Skill 参考 | `reme/builtin/config/` 和 `reme/builtin/skills/` |

使用 Node.js 22.13 或更高版本。测试和构建共用生成目录，请按顺序运行[站点检查](github-pages/README.md)。

```bash
cd github-pages
npm ci
npm test
npm run build
```

改完一篇指南，把中英文页面都打开。从侧边栏点进去，再点一次文中的链接，确认标题、所在栏目和目标章节都正确。命令示例在空工作区复制执行，核对输出。最后用 `cd ..` 回仓库根目录。

## 提交 Pull Request

回到仓库根目录，根据改动范围选择检查项。修改 Python 代码时运行下面的完整测试。单独执行 `pytest` 默认只跑 `tests/unit`，插件测试另行运行。若已构建 Docker 镜像，使用 `python tests/docker/smoke_image.py --image reme:smoke` 检查，把镜像标签换成实际值。

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short
pre-commit run --all-files
git diff --check
```

将工作分支推送到自己的 Fork，向 `agentscope-ai/ReMe` 的 `main` 分支发起 Pull Request。按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)说明以下内容。

- **用户能看到什么变化？** 给出改动前后的最小示例，关联已有 Issue。修改命令时，同步更新受影响的预设、Skill 和示例。
- **如何验证？** 列出运行过的命令、结果和跳过的检查。修复缺陷时，附上能复现原问题的回归测试。
- **已有工作区会受什么影响？** 说明命令、配置、权限或工作区文件的变化，以及用户需要采取的操作。

提交前用 `git diff --cached` 检查暂存内容。提交、日志和截图中都不要包含密钥、个人路径、真实会话、私有笔记和构建产物。
