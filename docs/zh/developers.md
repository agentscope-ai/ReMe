# 开发者导览

要让 Agent 查笔记、整理已有对话，先看[现成的接入方式](#choose)。想给 ReMe 增加命令、读懂新格式，或者把笔记存到自己的系统里，再选[一种扩展方式](#extensions)。

## 选一条开发路线 {#route}

| 你的目标 | 按这个顺序做 | 哪里可以停 |
| --- | --- | --- |
| 看懂一个现成的插件 | [离线跑通 Auto Finance](./plugins/index.md) → [读插件清单](./plugins/manifest.md) | 能从助手列表里找到 `auto-finance` 就行，暂时不用接行情或模型 |
| 给 ReMe 增加一条命令 | [写一个查邮件状态的 Job 和 Step](./plugins/job_step.md) → [测试与打包](./plugins/testing.md) | 只在本机使用时，验证 CLI 能返回正确状态就行。可以跳过会话采集和存储后端 |
| 处理自己的数据 | 从[下面四种扩展](#extensions)里选一种 → 用一条输入验证 → [打包](./plugins/testing.md) | 先跑通自己的例子。需要多个组件配合时，再看 [Auto Finance](../../plugins/auto-finance/README.md) 怎样把事件变成提醒 |
| 给主仓库提交改动 | [项目 README](../../README_ZH.md) → [跟着一条命令读代码](#trace) → [贡献指南](../../CONTRIBUTING_ZH.md) | 只改文档时，按贡献指南检查文档即可，无需写插件 |

## 先看看现有功能够不够 {#choose}

如果你只想说“记下这次超时的原因”，让助手写一份笔记就行。要让它每次都按“原因、影响、下一步”来写，可以给它一份操作说明。这两种需求都不用写插件。

| 想做到什么 | 从哪里开始 |
| --- | --- |
| 让 Codex 或 Claude Code 自己查笔记、改文件 | [接入你的 Agent](./quick_start_agent.md)，给它装 `reme-cli` Skill |
| 在已有应用里查一份项目摘要 | 从程序发 [HTTP 请求](./http_api.md)，或让支持 [MCP](./mcp.md) 的客户端调用工具 |
| 让助手以后整理故障时记下负责人 | 只改一个项目就[改整理任务](./manage_agent.md#task)，多处共用的步骤写成 [Skill](./skill_config.md) |
| 从已有的 Codex 或 Claude Code 日志自动整理记忆 | 先[选择允许采集的目录](./connector.md#start)，再用真实对话验证 |

## 什么时候值得写插件？ {#extensions}

如果 ReMe 还读不懂你的数据，或现有工具做不了你需要的事，就可以用插件给它加能力。插件是一个单独安装的 Python 包。它告诉 ReMe 自己提供哪些代码、默认怎么运行。

![接入新的会话日志，或从业务事件整理记忆](../figure/reme5/plugins.svg)

| 你遇到的问题 | 要写哪一部分 | 做到哪一步算跑通 |
| --- | --- | --- |
| 自研编程助手写的日志，ReMe 还读不懂 | [接入新 Harness](./plugins/harness_connector.md)，把日志还原成一问一答 | 追加一轮再重启，`m1` 到 `m4` 各出现一次 |
| 邮件系统报告同一封邮件投递了两次 | [领域 Context Agent](./plugins/domain_context_agent.md)，判断什么时候该提醒 | 处理同一事件两次，收件箱里只有一条提醒 |
| 笔记存在公司自己的文档库里 | [接入存储后端](./plugins/storage_backend.md)，先试只读 | Shell 和 Python 读到相同内容，尝试写入被拒绝 |
| 多个客户端都需要查邮件状态 | [自定义 Job 与 Step](./plugins/job_step.md)，给它们同一条查询命令 | 查 42 号返回 `accepted`，查 43 号返回 `delivered` |

最容易混淆的是前两种。**对话日志**里有“用户说了什么、助手什么时候答完”。**业务事件**里可能只有“42 号邮件投递失败”。前者要识别一轮对话的起止，后者要辨认同一件事后来有没有变化。

## 想看源码，先看一条命令怎么执行 {#trace}

先按[安装与启动](./installation.md#start)启动文件服务。在另一个终端执行下面两条命令，不需要模型或示例笔记。

```bash
reme help job=shell
reme shell cmd="echo hello"
```

第一条告诉你 `shell` 接收哪些参数。第二条打印 `hello`。按这条命令的执行顺序看，就能找到以后要改的地方。

| 你想知道什么 | 在代码里找什么 |
| --- | --- |
| 终端里的命令发到哪儿了？ | [CLI 入口](../../reme/reme.py)识别命令，[客户端](../../reme/services/cli/remote.py)把请求发给正在运行的服务 |
| 谁安排这件事？ | 在[内置配置](../../reme/builtin/config/file_system.yaml)里找 `jobs.shell`。一个 Job 就是一项任务，里面列出要按顺序执行的步骤 |
| 哪一步处理 `cmd`？ | 找到 `fs_shell_step`，打开 [Shell 步骤](../../reme/steps/file_system/execution.py)，看它怎样检查权限并调用文件系统 |
| 它用哪个文件系统？ | 同一份配置里 `file_system: default` 指向 `components.file_system.default`。[依赖管理代码](../../reme/core/dependencies.py)负责找到这个实例 |

比如，你只想把文件从本机换到 SQLite，直接[换存储配置](./file_system.md)就行。想让 ReMe 支持一种从没接过的存储，再去实现读写接口。两种情况下，客户端仍可以用原来的 `shell` 命令。

## 做完一个例子，怎么换成自己的业务？ {#next}

这四个例子可以单独做。每篇都在仓库外新建自己的目录，沿用同一个 Python 环境。切换练习前，先停掉占用默认端口的演示服务。

以邮件为例，如果只需要查投递状态，写一条查询命令就够了。后来想在重复投递时主动提醒，再接入事件源和领域助手。只有邮件系统还要提供原始对话或自己的文件库时，才需要考虑其他两种扩展。
