# ReMe 5 文档逐页复核

[七个栏目](../docs/.vitepress/routes.mjs)共 66 组中英文文档，加上首页、访问数据和根路径，共 137 页。每行链接到维护源，生成页同时核对[生成脚本](./scripts/generate-content.mjs)与最终页面。

两种语言都核对过代码或原始材料、操作顺序、措辞和示例后，勾选对应条目。历史评测核对论文、配置或已发布的数据，未重新训练或跑分。

## 快速开始

- [x] [认识 ReMe](../docs/zh/introduction.md) · [What is ReMe?](../docs/en/introduction.md)。用邮件重试串起笔记、决定和证据，首屏分流到三项练习。核对文件预设和默认采集起点。
- [x] [安装与启动](../docs/zh/installation.md) · [Install and run ReMe](../docs/en/installation.md)。对照安装依赖和启动配置，分开两个终端。用源码新环境验证 Local、SQLite、版本和健康检查。
- [x] [体验记忆](../docs/zh/quick_start.md) · [Explore memory](../docs/en/quick_start.md)。按顺序执行十段命令，核对去重计数、项目摘要和重复运行时保留旧文件的行为。
- [x] [接入你的 Agent](../docs/zh/quick_start_agent.md) · [Connect your agent](../docs/en/quick_start_agent.md)。对照内置 Skill 和客户端目录，验证安装、已有修改保护及跨会话读回。QwenPaw 依据命令实现核对。
- [x] [体验上下文](../docs/zh/quick_start_context.md) · [Explore context](../docs/en/quick_start_context.md)。分开选择模型和日志来源。用模拟模型与测试日志验证同一会话更新，检查手写项目摘要的边界。

## 使用手册

- [x] [使用导览](../docs/zh/guide.md) · [Find a guide](../docs/en/guide.md)。按“查原文、看决定、自动整理”分流。核对三种接入方式与其余 21 页的链接。
- [x] [CLI](../docs/zh/integration.md) · [CLI](../docs/en/integration.md)。跑通服务发现、参数、标准输入、本机任务和文件往返，区分命令输出与完整响应。
- [x] [MCP](../docs/zh/mcp.md) · [MCP](../docs/en/mcp.md)。实测网络 MCP 查询、令牌和 stdio 桥接下载，明确本机路径由客户端授权。
- [x] [HTTP API](../docs/zh/http_api.md) · [HTTP API](../docs/en/http_api.md)。实测 HTTP 401、422、任务失败及上传回执，区分首次上传、相同内容跳过和冲突拒绝。
- [x] [工作区与存储](../docs/zh/file_system.md) · [Workspace and storage](../docs/en/file_system.md)。对照文件预设、目录授权和存储实现。实测同一笔记的本机路径与服务路径，启动命令集中在安装页。
- [x] [读写笔记](../docs/zh/memory_files.md) · [Read and edit notes](../docs/en/memory_files.md)。在独立目录依次验证创建、补丁、标签、移动和删除。移动前先列目录核对目标。
- [x] [搜索笔记](../docs/zh/memory_search.md) · [Search notes](../docs/en/memory_search.md)。核对全文、标签和链接检索，验证翻页与双向引用。标签练习在新目录操作，保留原件行号。
- [x] [Shell](../docs/zh/shell.md) · [Shell](../docs/en/shell.md)。对照执行结果验证匹配、零匹配与文件缺失三种退出码，保留终端与服务端的引号边界。
- [x] [Python CodeAct](../docs/zh/python.md) · [Python CodeAct](../docs/en/python.md)。验证零匹配计数、三行待办合并为两项及带版本写回。保留来源路径和行号。
- [x] [查询摘要](../docs/zh/context.md) · [Query summaries](../docs/en/context.md)。分清 README 会话和快速开始项目，验证空结果以及两种练习各自的查询。
- [x] [采集会话](../docs/zh/connector.md) · [Capture sessions](../docs/en/connector.md)。核对两种日志目录、禁用另一来源和历史导入，实际解析两种语言的配置并跑采集测试。
- [x] [绑定项目目录](../docs/zh/project_memory.md) · [Bind project directories](../docs/en/project_memory.md)。实测绑定、查询、替换与解绑。将迁移和单独解绑分开，避免复制时误删绑定。
- [x] [管理后台助手](../docs/zh/manage_agent.md) · [Manage background agents](../docs/en/manage_agent.md)。实测暂停、恢复、备份任务、修改与回退。区分当前运行状态和待处理输入。
- [x] [主动提醒](../docs/zh/reminder.md) · [Reminders](../docs/en/reminder.md)。按接收、发送和查回执分层，核对查重、撤销及已读状态，运行收件箱测试。
- [x] [配置文件](../docs/zh/configuration.md) · [Configuration files](../docs/en/configuration.md)。核对配置继承、命令覆盖和访问范围，用临时配置实测可用命令。
- [x] [模型配置](../docs/zh/model_config.md) · [Model configuration](../docs/en/model_config.md)。对照三套后端配置，验证模型、思考强度、压缩阈值和环境变量覆盖。
- [x] [Skill 配置](../docs/zh/skill_config.md) · [Skill configuration](../docs/en/skill_config.md)。核对自定义 Skill 的目录和权限，验证助手可加载、普通客户端不能越权读取。
- [x] [服务与权限](../docs/zh/runtime.md) · [Services and permissions](../docs/en/runtime.md)。实测只读示例可列出项目，拒绝写入、读取会话及从 Shell 启动 Python。
- [x] [Job API](../docs/zh/reference/jobs.md) · [Job API](../docs/en/reference/jobs.md)。对齐标签副本和练习来源，核对参数生成逻辑，实际跑通生成页的 18 组命令。
- [x] [部署服务](../docs/zh/deployment.md) · [Deploy the service](../docs/en/deployment.md)。分开日志和停启操作，验证本地启动、Compose 解析、令牌权限和挂载。未启动容器。
- [x] [备份与恢复](../docs/zh/backup.md) · [Backup and recovery](../docs/en/backup.md)。统一练习工作区路径，实测 Local 和 SQLite 备份、恢复、检索及摘要读取。
- [x] [常见问题](../docs/zh/troubleshooting.md) · [Troubleshooting](../docs/en/troubleshooting.md)。按报错定位到服务、文件、索引或采集，实测健康状态、搜索和无效提醒编号。

## 工作原理

- [x] [设计与架构](../docs/zh/architecture.md) · [Architecture](../docs/en/architecture.md)。合并重复的会话流程，沿 CLI、Job、Step 和文件系统核对调用链，实测待办检索和项目摘要。
- [x] [记忆文件系统](../docs/zh/memory_fs.md) · [Memory file system](../docs/en/memory_fs.md)。核对路径授权、Local 原子替换和批量读取上限，实测同一路径读回笔记。
- [x] [Shell 执行原理](../docs/zh/shell_engine.md) · [Shell execution](../docs/en/shell_engine.md)。对照预检、重定向和管道代码，实测失败前后文件是否保留以及提前停止。
- [x] [Python 执行原理](../docs/zh/python_engine.md) · [Python execution](../docs/en/python_engine.md)。核对 WASI 隔离、命令权限交集和返回值，实测跨日待办及两处行号。
- [x] [索引架构](../docs/zh/indexes/overview.md) · [Index architecture](../docs/en/indexes/overview.md)。对照刷新与核对任务，说明就绪和刚写入内容可查的区别，检查真实健康响应。
- [x] [全文索引](../docs/zh/indexes/full_text.md) · [Full-text index](../docs/en/indexes/full_text.md)。去掉重复的倒排表介绍，核对 8 行排序窗口、BM25 和上下文行，实测三个查询。
- [x] [标签索引](../docs/zh/indexes/tags.md) · [Tag index](../docs/en/indexes/tags.md)。复用手册的标签副本，核对数量上限和排序规则，实测任一、全部、分页及组合检索。
- [x] [链接图索引](../docs/zh/indexes/links.md) · [Link graph index](../docs/en/indexes/links.md)。对照图遍历实现解释方向、深度和去重，说明先前练习产生的额外入链。
- [x] [上下文索引](../docs/zh/indexes/context.md) · [Context index](../docs/en/indexes/context.md)。核对摘要识别、空正文、分组和排序规则，实测写入前后项目列表变化。
- [x] [记忆范围](../docs/zh/memory.md) · [Memory scopes](../docs/en/memory.md)。区分手写项目笔记与目录绑定，按会话、项目、全局和插件范围整理摘要与依据。
- [x] [数据采集](../docs/zh/data_collection.md) · [Data collection](../docs/en/data_collection.md)。对照两种客户端和日志提交顺序，区分游标、版本与行号，保留期限统一指向手册。
- [x] [消息与调度](../docs/zh/inbox_scheduling.md) · [Messages and scheduling](../docs/en/inbox_scheduling.md)。核对唤醒、按项目分组、等待和分批规则，验证剩余材料与确认失败的恢复逻辑。
- [x] [Context Agent](../docs/zh/context_agent.md) · [Context Agents](../docs/en/context_agent.md)。对照输入权限、三次尝试和任务模板取值，合并重复的管理命令，运行调度及会话隔离测试。
- [x] [主动感知与提醒](../docs/zh/proactive.md) · [Proactive monitoring and reminders](../docs/en/proactive.md)。区分事件收件箱和提醒收件箱，根据代码核对同批重试、查重窗口及送达回执。

## 开发者

- [x] [开发者导览](../docs/zh/developers.md) · [Developer overview](../docs/en/developers.md)。纠正文件系统默认实例的来源，核对四种扩展入口，实测帮助和 Shell 调用。
- [x] [跑通第一个插件](../docs/zh/plugins/index.md) · [Run your first plugin](../docs/en/plugins/index.md)。验证独立环境安装、按名发现和加载，关闭采集与定时任务后读取助手状态。
- [x] [插件清单与配置](../docs/zh/plugins/manifest.md) · [Plugin manifest and configuration](../docs/en/plugins/manifest.md)。对照包入口、清单解析和合并顺序，验证覆盖运行间隔后仍保留两个步骤。
- [x] [接入新 Harness](../docs/zh/plugins/harness_connector.md) · [Harness Connector](../docs/en/plugins/harness_connector.md)。实装采集插件，重启后重复轮询和追加日志，验证 m1 到 m4 各写入一次。
- [x] [领域 Context Agent](../docs/zh/plugins/domain_context_agent.md) · [Domain Context Agent](../docs/en/plugins/domain_context_agent.md)。安装示例并用模拟模型跑完三次事件处理，核对提醒只写一次、处理完成后跳过。
- [x] [接入存储后端](../docs/zh/plugins/storage_backend.md) · [Storage backends](../docs/en/plugins/storage_backend.md)。实测 SQLite 启动和自定义只读存储，确认 Shell 写入被拒绝且 Python 回读不变。
- [x] [自定义 Job 与 Step](../docs/zh/plugins/job_step.md) · [Custom Jobs and Steps](../docs/en/plugins/job_step.md)。修正 internal 与发布清单冲突，实测三种可见性下的 CLI、HTTP 和 MCP 以及两类失败。
- [x] [插件测试与打包](../docs/zh/plugins/testing.md) · [Test and package a plugin](../docs/en/plugins/testing.md)。补回子 Shell 退出后的检查环境。在新环境安装 ReMe、Auto Finance 和四种示例 wheel 后逐个验证。
- [x] [Auto Finance](../plugins/auto-finance/README.md) · [Auto Finance](../docs/en/plugins/auto-finance.md)。核对改期、修订、采集和提醒条件。17 项模拟测试通过，关闭定时抓取后实测本地与 SQLite 的暂停、恢复及任务覆盖。
- [x] [项目 README](../README_ZH.md) · [Project README](../README.md)。核对连接器和插件的适用范围。用配套源码在新环境安装，连续两次执行 README 示例，摘要都与页面展示的结果一致。
- [x] [贡献指南](../CONTRIBUTING_ZH.md) · [Contributing](../CONTRIBUTING.md)。核对预设继承、贡献入口和站点来源。实测双终端读写，HTTP 与 MCP 共享工作区及会话回放等 32 项测试通过。

## 提示词

- [x] [智能体与工具](../reme/components/context_agent) · [Agents and tools](../reme/components/context_agent)。对照四个助手的任务和 18 个工具定义。区分收发角色和私有输入，共用系统提示词仅导出一次，逐项校验复制内容。
- [x] [技能](../reme/builtin/skills) · [Skills](../reme/builtin/skills)。对照三份双语 Skill 原文和加载逻辑。两种语言各跑通 12 组 CLI 示例，并通过 MCP 实测补丁、链接、文件头和删除。

## 评测与研究

- [x] [评测与论文总览](../docs/zh/research.md) · [Benchmarks and papers](../docs/en/research.md)。逐一复核五项统计范围，区分正确率、主动性与文件操作耗时。已在独立仓库验证历史检出命令。
- [x] [Remember Me, Refine Me](../docs/zh/papers/reme.md) · [Remember Me, Refine Me](../docs/en/papers/reme.md)。核对论文、经验提炼和检索代码。用超时与明确拒收说明如何检验经验能否复用。
- [x] [ExpG](../docs/zh/papers/expg.md) · [ExpG](../docs/en/papers/expg.md)。对照作者说明、调用分析模板和 Qwen3-32B 的三组 Pass@1，核算 BFCL-V3 的百分点差。
- [x] [HoMe](../docs/zh/papers/home.md) · [HoMe](../docs/en/papers/home.md)。对照论文、诊断与候选筛选代码。区分两种 Harness 含义，核对留出题与作答阶段的用量。
- [x] [LongMemEval](../docs/zh/benchmarks/longmemeval.md) · [LongMemEval](../docs/en/benchmarks/longmemeval.md)。核对 500 题全量和 250 题留出集、优化分组、查询用量及入口参数。
- [x] [BEAM](../docs/zh/benchmarks/beam.md) · [BEAM](../docs/en/benchmarks/beam.md)。对照三份配置和评分代码，区分普通评测与 HoMe 的长度、分级得分与通过率。
- [x] [MemLens](../docs/zh/benchmarks/memlens.md) · [MemLens](../docs/en/benchmarks/memlens.md)。复算 189 题准确率，核对统一排除的 6 题与未完成计零的规则，试跑只选一个场景。
- [x] [MobileMem-Omni](../docs/zh/benchmarks/mobilemem.md) · [MobileMem-Omni](../docs/en/benchmarks/mobilemem.md)。按 1,333 题复算三行准确率，核对图片路径、缺答原因和结果目录冲突。
- [x] [π-Bench](../docs/zh/benchmarks/pibench.md) · [π-Bench](../docs/en/benchmarks/pibench.md)。核对脚本的默认续跑行为、实验隔离、结果路径和两项指标，避免重复统计全局均值。
- [x] [Shell 性能评测](../benchmark/performance/README_ZH.md) · [Shell benchmarks](../benchmark/performance/README.md)。用 3,900 个样本重算中位数和 P95，核对 22 个一致性用例、发布源码和隔离环境。未重跑 Linux 计时。

## 博客

- [x] [博客目录](../docs/zh/blog/index.md) · [Blog index](../docs/en/blog/index.md)。核对双语文章入口，保留一段导读，直接提出同一消息编号为何出现两种投递结果。
- [x] [从记忆基础设施到上下文层](../docs/zh/blog/reme5.md) · [From memory infrastructure to a context layer](../docs/en/blog/reme5.md)。用教程笔记验证摘要命令、目录和原文，分清拟议测试、已观察到的结果及团队决定，保留示意图。

## 独立页面

- [x] [首页](../docs/zh/index.md) · [Home](../docs/en/index.md)。逐项复制并执行首页三个示例和四种摘要查询，核对双语结果、项目绑定与插件入口。
- [x] [访问数据](../docs/zh/traffic.md) · [Traffic](../docs/en/traffic.md)。在桌面和手机宽度核对近 30 天的访问数据链接、嵌入地址和主题切换。测试使用模拟统计页。

## 公共入口

- [x] [默认语言与根路径](../docs/index.md)。验证根路径默认进入中文首页，中英文入口可互相切换，并核对构建产物的跳转地址。

## 站外补充

- [x] [引擎说明](../rust/README_ZH.md) · [Engine README](../rust/README.md)。开发命令沿用仓库锁定的工具链。与引擎构建流程核对命令，验证 Bash 语法并执行两种语言的 10 段 Python 示例。
