# 开发者导览

要让现有助手读写笔记，先看[接入方式](#choose)。要支持新的日志格式、事件、存储或命令，选择[相应的插件示例](#extensions)。

使用文件系统和上下文层时，直接 `from reme import ReMe`。要开发有独立命令行、插件和访问凭据的应用，请用 `from reme.app import Application`，参考 [FlowLLM 开发指南](https://flowllm-ai.github.io/flowllm/zh/)。

## 选一条开发路线 {#route}

| 目标 | 从这里开始 | 验证结果 |
| --- | --- | --- |
| 看懂一个现成插件 | [运行示例](./plugins/index.md) → [读插件清单](./plugins/manifest.md) | 助手列表出现 `auto-finance` |
| 扩展 ReMe | [选一个示例](#extensions) → [测试与打包](./plugins/testing.md) | 换个环境仍能加载和运行 |
| 连接多个组件 | [Auto Finance](../../plugins/auto-finance/README.md) | 追踪一个事件如何进入记忆和提醒收件箱 |
| 参与主仓库开发 | [项目 README](../../README_ZH.md) → [跟踪调用](#trace) → [贡献指南](../../CONTRIBUTING_ZH.md) | 运行对应检查 |

## 改动放在哪里？ {#ownership}

| 要改什么 | 由谁负责 |
| --- | --- |
| 所有应用都需要的行为 | [`reme.app`](../../reme/app/__init__.py) 随 `reme-ai` 发布。它可以不加载任何 ReMe 插件运行，也不引用 ReMe 的应用代码。 |
| ReMe 的工作目录或协议输出 | [`reme.core`](../../reme/core/application.py) 负责组装 ReMe。它的[组件基类](../../reme/core/component.py)在 `reme.app.BaseComponent` 上增加了 `workspace_dirs` 和 `agent_root`。 |
| 某个功能需要新后端、Step 或 Task | 代码和资源跟着插件的[清单](./plugins/manifest.md)放。只有一个后端用的辅助代码就放在该后端的包里。 |
| 只想换一组插件或修改参数 | 选择[预设](./configuration.md)，或用自己的 YAML 文件覆盖配置。 |

## 先看看现有功能够不够 {#choose}

| 想做到什么 | 从哪里开始 |
| --- | --- |
| 让 Codex 或 Claude Code 自己查笔记、改文件 | [接入你的 Agent](./quick_start_agent.md)，给它装 `reme-cli` Skill |
| 在已有应用里查一份项目摘要 | 从程序发 [HTTP 请求](./http_api.md)，或让支持 [MCP](./mcp.md) 的客户端调用工具 |
| 让助手以后整理故障时记下负责人 | 只改一个项目就[改整理任务](./manage_agent.md#task)，多处共用的步骤写成 [Skill](./skill_config.md) |
| 从 Codex、Claude Code、OpenClaw 或 Hermes 会话自动整理记忆 | [选择允许采集的目录](./connector.md#start)。OpenClaw 和 Hermes 默认关闭，需[按来源开启](./connector.md#sqlite) |

## 什么时候值得写插件？ {#extensions}

ReMe 包含内置插件。独立安装的 Python 包也可声明自己的 `reme.plugins` 入口。根据输入和预期结果选一个例子。

![接入新的会话日志，或从业务事件整理记忆](../figure/reme5/plugins.svg)

| 你遇到的问题 | 要写哪一部分 | 做到哪一步算跑通 |
| --- | --- | --- |
| 自研编程助手写的日志，ReMe 还读不懂 | [接入新 Harness](./plugins/harness_connector.md)，把日志还原成一问一答 | 追加一轮再重启，`m1` 到 `m4` 各出现一次 |
| 邮件系统报告同一封邮件投递了两次 | [领域 Context Agent](./plugins/domain_context_agent.md)，判断什么时候该提醒 | 处理同一事件两次，收件箱里只有一条提醒 |
| 笔记存在公司自己的文档库里 | [接入存储后端](./plugins/storage_backend.md)，先试只读 | Shell 和 Python 读到相同内容，尝试写入被拒绝 |
| 多个客户端都需要查邮件状态 | [自定义 Job 与 Step](./plugins/job_step.md)，给它们同一条查询命令 | 查 42 号返回 `accepted`，查 43 号返回 `delivered` |

**对话日志**要识别一轮对话何时结束。**业务事件**要判断同一件事有没有新进展。

## 想看源码，先看一条命令怎么执行 {#trace}

[启动文件服务](./installation.md#start)，在终端二查参数，再执行一次返回 `hello` 的命令。

```bash
reme help name=shell
reme shell cmd="echo hello"
```

| 你想知道什么 | 在代码里找什么 |
| --- | --- |
| 终端里的命令发到哪儿了？ | [CLI 入口](../../reme/__main__.py)识别命令，[客户端](../../reme/app/services/cli/commands.py)把请求发给正在运行的服务 |
| 谁安排这件事？ | 在[内置配置](../../reme/plugins/file_system/plugin.yaml)里找 `defaults.jobs.shell`。一个 Job 就是一项任务，里面列出要按顺序执行的步骤 |
| 哪一步处理 `cmd`？ | 找到 `fs_shell_step`，打开 [Shell 步骤](../../reme/plugins/file_system/steps/execution.py)，看它怎样检查权限并调用文件系统 |
| 它用哪个文件系统？ | [文件步骤](../../reme/plugins/file_system/steps/base.py)用 `Ref` 声明依赖。`shell` 省略实例名，[依赖解析](../../reme/app/core/dependencies.py)选用 `components.file_system.file-system.default` |

切换到 SQLite 只需[改存储配置](./file_system.md)，客户端仍用 `shell`。

## 导入数据类型 {#schemas}

[应用协议](../../reme/core/schema/__init__.py)提供路径、错误和图片预览。导入这些类型不会加载插件。[文件系统协议](../../reme/plugins/file_system/schema/__init__.py)提供存储、文档、链接、图遍历和文件工具的请求与结果。扩展插件使用这些类型时，在清单中声明对 `file-system` 的依赖。

```python
from reme.core.schema import BackendPath, FileSystemError, RemePath, ViewImageResult
from reme.plugins.file_system.schema import FileNode, FileStat, ShellRequest, TraverseGraph
```

## 准备示例环境 {#next}

使用 Python 3.11+，在 [ReMe 仓库](https://github.com/agentscope-ai/ReMe/tree/main/) 根目录运行以下命令。

```bash
pip install -e ".[core,dev,python]"
```

示例使用 Bash 或 Zsh。安装和校验会执行包内代码，请使用可信来源。

在仓库外为每个示例单建目录，复用开发环境。切换示例前先停掉占用同一端口的服务。先验证一个最小输入，再把模拟数据换成自己的来源，检查重复输入、权限和失败重试。
