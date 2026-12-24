# ReMe 5 文档站目录讨论稿

**已定主题｜从记忆基础设施到上下文层**

From Memory Infrastructure to a Context Layer for AI Agents

**本轮范围**　[首页](./DESIGN.md#home)和七个 Tab 已在本地预览中更新。「快速开始」已按五篇组织。查看[完整目录树与页面路径](./DESIGN.md#site-tree)和[逐页复核清单](./DOCS_REVIEW.md)。

## 1. 先看整站目录

**已定｜顶栏去掉「首页」Tab，保留首页。** 桌面和手机上都可以点击左上角 ReMe Logo 回到当前语言的首页，中文为 `/zh/`，英文为 `/en/`。

**中文顶栏**　快速开始 ｜ 使用手册 ｜ 工作原理 ｜ 开发者 ｜ 提示词 ｜ 评测与研究 ｜ 博客

**英文顶栏**　Quick Start ｜ Guides ｜ How it works ｜ Developers ｜ Prompts ｜ Benchmarks & Research ｜ Blog

「使用手册」合并实践指南、已有 Agent 接入、API 与配置。「开发者」独立收录扩展开发和参与贡献。

| Tab | 读者打开它想解决什么 | 侧栏分组 |
| --- | --- | --- |
| **快速开始** | ReMe 能帮我做什么，怎样试一次？ | 开始使用、动手实践 |
| **使用手册** | 怎样接入并使用 ReMe，在哪里查参数和配置？ | 导览与接入、笔记与搜索、摘要与提醒、配置与参考、部署与维护 |
| **工作原理** | 记忆如何支持 Agent 对当前任务的判断？ | 整体架构、记忆基础设施、索引与检索、上下文层 |
| **开发者** | 怎样为 ReMe 增加能力？ | 开发入门、扩展能力、测试与打包、领域示例、开源项目 |
| **提示词** | 各个 Agent 收到什么任务，可以用哪些 Skill 和工具？ | 智能体、技能、工具 |
| **评测与研究** | ReMe 在哪些任务上做过验证？怎样复现结果、引用论文？ | 评测与研究、性能评测 |
| **博客** | ReMe 为什么这样设计？ | 文章列表 |

这套分法借鉴了 [OpenViking 的文档目录](https://docs.openviking.ai/zh/)和[编写规范](https://github.com/volcengine/OpenViking/blob/af9303a9d628165ba4ef1a13ac1de988980b96f9/docs/CONTRIBUTING.md)。用户可以从操作示例直接跳到同一栏目里的参数表。ReMe 的「提示词」可以直接查看和切换内置指令，建议继续保留独立入口。

### 网址和 Tab 怎样对应

首页保留 `/zh/` 和 `/en/`。正文按语言、Tab、页面分层，侧栏分组调整时尽量不改变网址。下表以中文为例，英文只替换语言前缀。

| Tab | 示例 |
| --- | --- |
| 快速开始 | `/zh/start/` 跳转到 `/zh/start/introduction` |
| 使用手册 | `/zh/guide`、`/zh/guide/memory_search` |
| 工作原理 | `/zh/principles/memory` |
| 开发者 | `/zh/developers` |
| 提示词 | `/zh/prompts`、`/zh/prompts/skills` |
| 评测与研究 | `/zh/research`、`/zh/research/performance` |
| 博客 | `/zh/blog/` |

[路由表](../docs/.vitepress/routes.mjs)同时提供导航分组和网址。Markdown 继续用仓库内相对路径，构建时生成分层链接。旧网页地址保留跳转，带上查询参数和页内锚点。站内搜索、站点地图、语言切换和 llms.txt 使用新地址。

### 主题怎样贯穿这些 Tab

以邮件服务为例。客户端发送超时，Agent 准备增加两次重试。它需要先弄清三件事。

| 读者关心的问题 | ReMe 能提供什么 | 在哪里讲 |
| --- | --- | --- |
| 之前发生了什么？ | 从项目笔记查到邮件在客户端超时前已被服务器接收，能回到原文核对。 | 记忆基础设施、读写与检索 |
| 现在能增加重试次数吗？ | 项目记忆保留了暂不增加重试次数的理由。同一进程内已验证去重，重启后是否还会重复投递仍未知。等新测试有了结果，Context Agent 可以据此修订这条记录。 | 上下文层、Context Agent |
| 谁需要知道这个变化？ | 编码 Agent 可按权限查询项目决定。若领域 Agent 发现需要人处理的变化，可把依据和建议写入个人助手的收件箱。 | 上下文查询、主动提醒、领域扩展 |

**从“过去记录了什么”到“今天做决定时，哪些信息仍然有用”。** 记忆基础设施让信息可以保存、检索、修改和核实。上下文层在此基础上，结合新材料持续维护结论、适用范围和待解决的问题，供不同 Agent 使用。「换个 Agent 接着做」是其中一种用法。项目决策、长期偏好、持续关注领域变化也值得独立展示。

## 2. 每个 Tab 放哪些文档

[当前目录树](./DESIGN.md#site-tree)列出实际导航标题和页面路径。下文按相同顺序讨论内容和候选标题，链接指向中文内容源。**直达**表示复用已有章节。

### 01　快速开始

| 分组 | 文档 | 主要内容 |
| --- | --- | --- |
| 开始使用 | [认识 ReMe](../docs/zh/introduction.md) | 首屏提供安装和三篇实践教程入口，用重复邮件说明新证据如何改变决定。 |
| 开始使用 | [安装与启动](../docs/zh/installation.md) | 区分文件服务与完整服务，默认用 Local 验证版本、连接和命令。 |
| 动手实践 | [体验记忆](../docs/zh/quick_start.md) | 无需模型，检索两份笔记，用 Shell 和 Python 核对证据，保存并读回项目摘要。 |
| 动手实践 | [接入你的 Agent](../docs/zh/quick_start_agent.md) | 安装并核对 Skill，在新会话中读回约定，换客户端验证项目决定。 |
| 动手实践 | [体验上下文](../docs/zh/quick_start_context.md) | 选择模型与会话来源，根据会话编号核对更新，区分各类摘要的处理条件。 |

三篇教程可以独立开始。前两篇可共用文件服务。第三篇默认使用独立工作区，读取授权目录里的新对话，也支持通过 Skill 主动查询。

### 02　使用手册

按任务分成 5 组，共 22 篇。先写清如何读写和搜索笔记，再讲如何用 Shell 和 Python 批量处理。查询已有摘要无需模型，自动采集和整理对话需要选择日志来源和模型。每篇先交代前提和操作，再说明预期结果与排查方法。

| 顺序 | 分组 | 中文 | English | 进度 |
| --- | --- | --- | --- | --- |
| 01 | 导览与接入 | [使用导览](../docs/zh/guide.md) | [Find a guide](../docs/en/guide.md) | 正文已完成 |
| 02 | 导览与接入 | [CLI](../docs/zh/integration.md) | [CLI](../docs/en/integration.md) | 正文已完成 |
| 03 | 导览与接入 | [MCP](../docs/zh/mcp.md) | [MCP](../docs/en/mcp.md) | 正文已完成 |
| 04 | 导览与接入 | [HTTP API](../docs/zh/http_api.md) | [HTTP API](../docs/en/http_api.md) | 正文已完成 |
| 05 | 笔记与搜索 | [工作区与存储](../docs/zh/file_system.md) | [Workspace and storage](../docs/en/file_system.md) | 正文已完成 |
| 06 | 笔记与搜索 | [读写笔记](../docs/zh/memory_files.md) | [Read and edit notes](../docs/en/memory_files.md) | 正文已完成 |
| 07 | 笔记与搜索 | [搜索笔记](../docs/zh/memory_search.md) | [Search notes](../docs/en/memory_search.md) | 正文已完成 |
| 08 | 笔记与搜索 | [Shell](../docs/zh/shell.md) | [Shell](../docs/en/shell.md) | 正文已完成 |
| 09 | 笔记与搜索 | [Python CodeAct](../docs/zh/python.md) | [Python CodeAct](../docs/en/python.md) | 正文已完成 |
| 10 | 摘要与提醒 | [查询摘要](../docs/zh/context.md) | [Query summaries](../docs/en/context.md) | 正文已完成 |
| 11 | 摘要与提醒 | [采集会话](../docs/zh/connector.md) | [Capture sessions](../docs/en/connector.md) | 正文已完成 |
| 12 | 摘要与提醒 | [绑定项目目录](../docs/zh/project_memory.md) | [Bind project directories](../docs/en/project_memory.md) | 正文已完成 |
| 13 | 摘要与提醒 | [管理后台助手](../docs/zh/manage_agent.md) | [Manage background agents](../docs/en/manage_agent.md) | 正文已完成 |
| 14 | 摘要与提醒 | [主动提醒](../docs/zh/reminder.md) | [Reminders](../docs/en/reminder.md) | 正文已完成 |
| 15 | 配置与参考 | [配置文件](../docs/zh/configuration.md) | [Configuration files](../docs/en/configuration.md) | 正文已完成 |
| 16 | 配置与参考 | [模型配置](../docs/zh/model_config.md) | [Model configuration](../docs/en/model_config.md) | 正文已完成 |
| 17 | 配置与参考 | [Skill 配置](../docs/zh/skill_config.md) | [Skill configuration](../docs/en/skill_config.md) | 正文已完成 |
| 18 | 配置与参考 | [服务与权限](../docs/zh/runtime.md) | [Services and permissions](../docs/en/runtime.md) | 正文已完成 |
| 19 | 配置与参考 | [Job API](../docs/zh/reference/jobs.md) | [Job API](../docs/en/reference/jobs.md) | 导读已完成，参数表自动生成 |
| 20 | 部署与维护 | [部署服务](../docs/zh/deployment.md) | [Deploy the service](../docs/en/deployment.md) | 正文已完成 |
| 21 | 部署与维护 | [备份与恢复](../docs/zh/backup.md) | [Backup and recovery](../docs/en/backup.md) | 正文已完成 |
| 22 | 部署与维护 | [常见问题](../docs/zh/troubleshooting.md) | [Troubleshooting](../docs/en/troubleshooting.md) | 正文已完成 |

Job API 的 Markdown 源文件维护查询示例和读表说明。参数表、示例和可见范围由[生成脚本](./scripts/generate-content.mjs)读取内置配置后补齐。

使用导览按任务链接到其余 21 篇。CLI、MCP 和 HTTP API 分别介绍三种接入方式。采集会话讲允许 ReMe 读取哪些聊天记录。模型配置讲用哪个模型整理记录。这三件事可以分别设置。

### 03　工作原理

四组共 14 篇，中英文正文均已完成。设计与架构串联其余 13 篇，正文中的源码链接用于核对具体实现。

| 顺序 | 分组 | 中文源文件 | 英文源文件 | 进度 |
| --- | --- | --- | --- | --- |
| 01 | 整体架构 | [设计与架构](../docs/zh/architecture.md) | [Architecture](../docs/en/architecture.md) | 正文已完成 |
| 02 | 记忆基础设施 | [记忆文件系统](../docs/zh/memory_fs.md) | [Memory file system](../docs/en/memory_fs.md) | 正文已完成 |
| 03 | 记忆基础设施 | [Shell 执行原理](../docs/zh/shell_engine.md) | [Shell execution](../docs/en/shell_engine.md) | 正文已完成 |
| 04 | 记忆基础设施 | [Python 执行原理](../docs/zh/python_engine.md) | [Python execution](../docs/en/python_engine.md) | 正文已完成 |
| 05 | 索引与检索 | [索引架构](../docs/zh/indexes/overview.md) | [Index architecture](../docs/en/indexes/overview.md) | 正文已完成 |
| 06 | 索引与检索 | [全文索引](../docs/zh/indexes/full_text.md) | [Full-text index](../docs/en/indexes/full_text.md) | 正文已完成 |
| 07 | 索引与检索 | [标签索引](../docs/zh/indexes/tags.md) | [Tag index](../docs/en/indexes/tags.md) | 正文已完成 |
| 08 | 索引与检索 | [链接图索引](../docs/zh/indexes/links.md) | [Link graph index](../docs/en/indexes/links.md) | 正文已完成 |
| 09 | 索引与检索 | [上下文索引](../docs/zh/indexes/context.md) | [Context index](../docs/en/indexes/context.md) | 正文已完成 |
| 10 | 上下文层 | [记忆范围](../docs/zh/memory.md) | [Memory scopes](../docs/en/memory.md) | 正文已完成 |
| 11 | 上下文层 | [数据采集](../docs/zh/data_collection.md) | [Data collection](../docs/en/data_collection.md) | 正文已完成 |
| 12 | 上下文层 | [消息与调度](../docs/zh/inbox_scheduling.md) | [Messages and scheduling](../docs/en/inbox_scheduling.md) | 正文已完成 |
| 13 | 上下文层 | [Context Agent](../docs/zh/context_agent.md) | [Context Agents](../docs/en/context_agent.md) | 正文已完成 |
| 14 | 上下文层 | [主动感知与提醒](../docs/zh/proactive.md) | [Proactive monitoring and reminders](../docs/en/proactive.md) | 正文已完成 |

### 04　开发者

按开发顺序分为 5 组，共 11 篇。先选扩展方式，跑通一个现有插件，再按需求选择实现和测试。中英文正文均已完成。

| 序号 | 侧栏分组 | 中文 | English | 进度 |
| --- | --- | --- | --- | --- |
| 01 | 开发入门 | [开发者导览](../docs/zh/developers.md) | [Developer overview](../docs/en/developers.md) | 正文已完成 |
| 02 | 开发入门 | [跑通第一个插件](../docs/zh/plugins/index.md) | [Run your first plugin](../docs/en/plugins/index.md) | 正文已完成 |
| 03 | 开发入门 | [插件清单与配置](../docs/zh/plugins/manifest.md) | [Plugin manifest and configuration](../docs/en/plugins/manifest.md) | 正文已完成 |
| 04 | 扩展能力 | [接入新 Harness](../docs/zh/plugins/harness_connector.md) | [Harness Connector](../docs/en/plugins/harness_connector.md) | 正文已完成 |
| 05 | 扩展能力 | [领域 Context Agent](../docs/zh/plugins/domain_context_agent.md) | [Domain Context Agent](../docs/en/plugins/domain_context_agent.md) | 正文已完成 |
| 06 | 扩展能力 | [接入存储后端](../docs/zh/plugins/storage_backend.md) | [Storage backends](../docs/en/plugins/storage_backend.md) | 正文已完成 |
| 07 | 扩展能力 | [自定义 Job 与 Step](../docs/zh/plugins/job_step.md) | [Custom Jobs and Steps](../docs/en/plugins/job_step.md) | 正文已完成 |
| 08 | 测试与打包 | [插件测试与打包](../docs/zh/plugins/testing.md) | [Test and package a plugin](../docs/en/plugins/testing.md) | 正文已完成 |
| 09 | 领域示例 | [Auto Finance](../plugins/auto-finance/README.md) | [Auto Finance](../docs/en/plugins/auto-finance.md) | 正文已完成 |
| 10 | 开源项目 | [项目 README](../README_ZH.md) | [Project README](../README.md) | 正文已完成 |
| 11 | 开源项目 | [贡献指南](../CONTRIBUTING_ZH.md) | [Contributing](../CONTRIBUTING.md) | 正文已完成 |

项目 README、贡献指南和中文版 Auto Finance 由仓库原文生成。更新时直接修改表中对应的源文件，再运行站点测试和构建。

例如，让 Codex 调用 ReMe，去「使用手册」。想让 ReMe 读懂一种新的 Agent 日志格式，去「开发者」。

### 05　提示词

保留当前[交互浏览器](../docs/.vitepress/theme/AgentExplorer.vue)，沿用 `prompts` 和 `reference/skills` 两个入口。

| 分组 | 查看内容 |
| --- | --- |
| Agent | 会话、项目、全局和领域 Agent 的系统提示词与任务指令 |
| Skill | `reme-cli`、`reme-fs-mcp`、`reme-record` 等技能的说明与正文 |
| Tool | 工具说明、条件版本、原始模板与参数 |

### 06　评测与研究

按主题分为 6 组、10 页。中英文正文已补齐，保留论文原文、历史版本代码和实验入口。

| 顺序 | 分组 | 中文 | 英文 | 进度 |
| --- | --- | --- | --- | --- |
| 01 | 导读 | [评测与论文总览](../docs/zh/research.md) | [Benchmarks and papers](../docs/en/research.md) | 正文已完成 |
| 02 | 研究论文 | [Remember Me, Refine Me](../docs/zh/papers/reme.md) | [Remember Me, Refine Me](../docs/en/papers/reme.md) | 正文已完成 |
| 03 | 研究论文 | [ExpG](../docs/zh/papers/expg.md) | [ExpG](../docs/en/papers/expg.md) | 正文已完成 |
| 04 | 研究论文 | [HoMe](../docs/zh/papers/home.md) | [HoMe](../docs/en/papers/home.md) | 正文已完成 |
| 05 | 长期记忆与长对话 | [LongMemEval](../docs/zh/benchmarks/longmemeval.md) | [LongMemEval](../docs/en/benchmarks/longmemeval.md) | 正文已完成 |
| 06 | 长期记忆与长对话 | [BEAM](../docs/zh/benchmarks/beam.md) | [BEAM](../docs/en/benchmarks/beam.md) | 正文已完成 |
| 07 | 多模态记忆 | [MemLens](../docs/zh/benchmarks/memlens.md) | [MemLens](../docs/en/benchmarks/memlens.md) | 正文已完成 |
| 08 | 多模态记忆 | [MobileMem-Omni](../docs/zh/benchmarks/mobilemem.md) | [MobileMem-Omni](../docs/en/benchmarks/mobilemem.md) | 正文已完成 |
| 09 | 主动助手 | [π-Bench](../docs/zh/benchmarks/pibench.md) | [π-Bench](../docs/en/benchmarks/pibench.md) | 正文已完成 |
| 10 | 文件系统性能 | [Shell 性能评测](../benchmark/performance/README_ZH.md) | [Shell benchmarks](../benchmark/performance/README.md) | 正文已完成 |

每项评测标明版本、任务、实验设置、指标和复现入口。五项记忆与上下文评测链接到[历史评测材料](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark)，沿用实验当时的版本标记。ReMe 5 的成绩等实测后再发布。Shell 单独展示结果一致性和运行耗时，保留 `performance` 原网址。

论文条目给出研究问题、主要结论、原文、代码及 BibTeX。项目本身的[软件引用](../README_ZH.md)单列。

### 07　博客

[博客列表](../docs/zh/blog/index.md)保留原入口。[《ReMe 5：从记忆基础设施到上下文层》](../docs/zh/blog/reme5.md)用两次邮件重试测试讲清该保留哪些原始记录、该改哪条结论，再用 Auto Finance 的会议改期说明哪些变化值得提醒。

## 3. 初版目录的调整记录

| 原版 | 调整方向 |
| --- | --- |
| 首页用「换个 Agent，接着做」开场 | [本地首页](../docs/.vitepress/theme/HomePage.vue)围绕「从记忆基础设施到上下文层」展开。示例展示结论怎么更新、原文如何核对、不同 Agent 怎么使用。 |
| 「核心能力」下有文件操作、四类索引和上下文 | 原理归「工作原理」，操作归「使用手册」。按主题互链。 |
| 「入门」里还有仓库介绍、评测与贡献 | [项目介绍](../README_ZH.md)放在「开发者」下的「开源项目」，性能评测归「评测与研究」，参与贡献归「开发者」。[站点统计](../docs/zh/traffic.md)继续独立。 |
| 中英文「上下文索引」首段与查询指南对预设的描述不一致 | 已统一说明。[文件预设](../reme/builtin/config/file_system.yaml)已能查询已有摘要，[默认预设](../reme/builtin/config/default.yaml)进一步支持自动采集和整理。 |

## 4. 后续讨论

「工作原理」已覆盖记忆基础设施、索引与检索和上下文层。「使用手册」的 5 组、22 篇已补齐。「开发者」5 组、11 篇中英文正文已补齐。
