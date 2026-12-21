# 开源贡献

ReMe 特别欢迎两类插件。熟悉某个领域的工作流程，可以开发 **Context Agent**，决定新证据如何改变记忆。熟悉某个编码助手的日志格式，可以开发 **Harness Connector**，让 ReMe 接收它的会话。

如果只想让现有 Agent 读写 ReMe 里的笔记，按 [Skill + CLI 接入指南](./integration.md)操作即可。

## 开发领域 Context Agent

先选一个需要长期跟踪的问题。例如，研究团队引用的论文发布了修订版。哪些笔记应该改？什么时候需要打断读者？

| 模拟输入 | 预期行为 |
| --- | --- |
| 没有新版本 | 保留原笔记，不发送提醒 |
| 新版本只修正了实验参数的描述 | 更新笔记并标明来源和版本，不发送提醒 |
| 修订推翻了项目正在引用的结论 | 更新结论，向指定收件人发送一条带依据的提醒 |
| 提醒提交后，处理在确认消息前中断 | 重试时沿用同一事件键，不重复提醒 |

这是一个任务示例。你也可以跟踪邮件、项目进度或业务事件。先写出一条新消息、已有笔记和期望的处理结果，再决定需要哪些工具。

1. 参考 [Auto Finance](https://reme.agentscope.io/zh/plugins/auto-finance) 和 `plugins/auto-finance/`。Connector 负责采集证据，领域任务定义哪些变化值得记录或提醒。
2. 按[领域 Context Agent 指南](./plugins/domain_context_agent.md)写清数据来源、时效、可读写范围和提醒条件。复用已有的收件箱、调度和提醒机制。
3. 在插件目录用模拟数据覆盖上面四类情况。检查笔记内容、收件箱的确认状态和提醒数量。参考 `plugins/auto-finance/tests/test_auto_finance.py`。

## 开发 Harness Connector

Harness 是保存 Agent 会话的工具，例如 Codex 和 Claude Code。接入另一种日志格式时，先准备一份只含两轮对话的模拟日志。

1. 按 [Harness Connector 示例](./plugins/harness_connector.md)解析会话、轮次、工作目录和最终回复。可对照 `reme/components/connector/harness/` 中的 Codex 和 Claude Code 实现。
2. 在独立工作区设置 `start_at: beginning`，从头读取样例，追加第三轮，再重启并轮询。确认三轮都只出现一次。模拟写入失败，检查重试后未确认的消息仍可处理。
3. 验证敏感字段已脱敏，未授权的路径无法读取。接入完整来源时，还要检查[上下文查询](./context.md)和资源清理。

可从 `tests/unit/test_context_layer.py` 中的重启和未确认消息测试开始。两类插件的注册、安装和启用方式见[插件开发指南](./plugins/index.md)。

## 从一个小改动开始

| 方向 | 可以提交的改动 | 怎么验证 |
| --- | --- | --- |
| 文档与示例 | 按[快速开始](./quick_start.md)在空工作区操作，补上容易遗漏的步骤 | 从头运行中英文示例，核对实际输出 |
| [文件系统与存储](./file_system.md) | 对照 `reme/components/storage/base.py`，补一条文件被并发修改的测试 | 确认旧版本不能覆盖新内容，检查工作区边界 |
| [Shell](./shell.md) | 在 `tests/unit/test_shell_batching.py` 增加管道提前结束的用例 | 对照输出和退出码，确认读到足够内容后停止读取 |
| [记忆检索](./memory_search.md) | 用两篇模拟笔记复现遗漏或误匹配 | 检查返回的原文和行号，重建索引后再次查询 |
| 性能评测 | 在 `benchmark/performance/shell/cases.py` 增加一条有预期输出的真实任务 | 先比较 Bash、Local、SQLite 的结果，再报告环境、次数、中位数和 P95 |

也欢迎直接[反馈问题或提出需求](https://github.com/agentscope-ai/ReMe/issues)。先查找已有讨论，附上能复现问题的最小配置和命令，说明实际结果与预期。提出新功能时，给出一个用户会怎么使用它的例子。

## 本地验证

在仓库根目录使用独立的 Python 3.11+ 环境。先运行与改动相关的测试。例如，修改会话采集时可以运行以下命令。

```bash
python -m pip install -e ".[core,dev]"
python -m pytest tests/unit/test_context_layer.py -q
```

修改插件时，先安装插件，让 ReMe 能通过名称找到它。校验会导入插件代码，只对可信插件执行。以 Auto Finance 为例。

```bash
python -m pip install -e ./plugins/auto-finance
reme plugins validate ./plugins/auto-finance
python -m pytest plugins/auto-finance/tests -q
```

提交代码前运行以下检查。测试使用临时工作区，外部服务用模拟数据替代。

```bash
python -m pytest tests/unit tests/integration tests/docker -q --tb=short
pre-commit run --all-files
```

修改文档时，同步更新 `docs/zh/` 和 `docs/en/`。站点概览来自根目录的 `README_ZH.md` 和 `README.md`。使用 Node.js 22.13+ 构建并检查站点。

```bash
cd github-pages
npm ci
npm test
npm run build
```

## 提交 Pull Request

- **用户能看到什么变化？** 给出最小示例和预期结果，有相关 Issue 时附上链接。修改 CLI 或 Job 时，同步更新配置、Skill 和示例。
- **如何验证？** 列出运行的命令、结果和跳过的检查。修复缺陷时，附上能复现原问题的测试。
- **已有工作区会受什么影响？** 说明命令、配置、文件格式或权限的变化，以及用户需要采取的操作。工作区文件是事实来源，索引和缓存应能重建。

提交前检查代码、样例和日志，移除密钥、令牌、个人路径、真实会话和私有记忆。
