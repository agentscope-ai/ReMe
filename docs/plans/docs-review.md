# ReMe 双语文档逐篇核对表

[站点导航](../.vitepress/routes.mjs)有 7 个栏目，每种语言 69 页，合计 138 页。每行列出一组中英文文章、它回答的问题和核对时使用的源码。自动生成的页面指向维护入口。研究文章链接到实验当时的代码。

[快速开始](#start) · [使用手册](#guide) · [工作原理](#principles) · [开发者](#developers) · [提示词](#prompts) · [评测与研究](#research) · [博客](#blog)

首页和访问统计独立于内容导航。首页示例取自安装与记忆练习，统计页由 [TrafficPage](../.vitepress/theme/TrafficPage.vue) 渲染。内部计划不发布。

<a id="start"></a>

## 快速开始 · 5

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [认识 ReMe](../zh/introduction.md) · [EN](../en/introduction.md) | 从共享文件、采集范围选练习 | [`application/host.py`](../../reme/core/application/host.py) |
| ✓ | [安装与启动](../zh/installation.md) · [EN](../en/installation.md) | 安装、选择启动方式、检查服务 | [`pyproject.toml`](../../pyproject.toml) |
| ✓ | [体验记忆](../zh/quick_start.md) · [EN](../en/quick_start.md) | 两份笔记、两项待办、一条可回查的决定 | [`steps/list_context.py`](../../reme/plugins/file_system/steps/list_context.py) |
| ✓ | [接入你的 Agent](../zh/quick_start_agent.md) · [EN](../en/quick_start_agent.md) | 手动验证、按客户端安装 Skill、开新会话读回原文 | [`reme-cli/SKILL.md`](../../reme/builtin/skills/reme-cli/SKILL.md) |
| ✓ | [体验上下文](../zh/quick_start_context.md) · [EN](../en/quick_start_context.md) | 选择模型和日志、用同一会话核对前后结论 | [`config/default.yaml`](../../reme/builtin/config/default.yaml) |

<a id="guide"></a>

## 使用手册 · 22

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [使用导览](../zh/guide.md) · [EN](../en/guide.md) | 按任务和客户端进入手册 | [`reme/__main__.py`](../../reme/__main__.py) |
| ✓ | [CLI](../zh/integration.md) · [EN](../en/integration.md) | 连接、传参、读取结果、传输本地文件 | [`services/cli.py`](../../app/src/services/cli.py) |
| ✓ | [HTTP API](../zh/http_api.md) · [EN](../en/http_api.md) | 请求、错误、SSE 和文件传输 | [`services/http.py`](../../app/src/services/http.py) |
| ✓ | [MCP](../zh/mcp.md) · [EN](../en/mcp.md) | 连接、发现工具、核对可见范围 | [`services/mcp.py`](../../app/src/services/mcp.py) |
| ✓ | [嵌入 Python 应用](../zh/embedding.md) · [EN](../en/embedding.md) | 在独立工作区调用 Job、消费流、关闭应用 | [`core/application.py`](../../app/src/core/application.py) |
| ✓ | [工作区与存储](../zh/file_system.md) · [EN](../en/file_system.md) | 选择存储、理解路径、处理并发写入 | [`components/storage`](../../reme/plugins/file_system/components/storage) |
| ✓ | [读写笔记](../zh/memory_files.md) · [EN](../en/memory_files.md) | 从草稿到补丁、文件头和改名 | [`steps/update_frontmatter.py`](../../reme/plugins/file_system/steps/update_frontmatter.py) |
| ✓ | [搜索笔记](../zh/memory_search.md) · [EN](../en/memory_search.md) | 用关键词、标签和引用定位笔记 | [`steps/search.py`](../../reme/plugins/file_system/steps/search.py) |
| ✓ | [Shell](../zh/shell.md) · [EN](../en/shell.md) | 命令、管道、退出状态与限额 | [`shell/registry.py`](../../reme/plugins/file_system/components/file_system/shell/registry.py) |
| ✓ | [Python CodeAct](../zh/python.md) · [EN](../en/python.md) | 脚本中的文件操作、输出与错误处理 | [`python/sdk.py`](../../reme/plugins/file_system/components/file_system/python/sdk.py) |
| ✓ | [查询摘要](../zh/context.md) · [EN](../en/context.md) | 按范围、标识和页码读取已有摘要 | [`steps/list_context.py`](../../reme/plugins/file_system/steps/list_context.py) |
| ✓ | [采集会话](../zh/connector.md) · [EN](../en/connector.md) | 启用来源、核对进度、导入历史、清理副本 | [`connector/harness`](../../reme/plugins/context/components/connector/harness) |
| ✓ | [绑定项目目录](../zh/project_memory.md) · [EN](../en/project_memory.md) | 绑定和移动目录、验证项目匹配 | [`steps/manage_project.py`](../../reme/plugins/context/steps/manage_project.py) |
| ✓ | [管理后台助手](../zh/manage_agent.md) · [EN](../en/manage_agent.md) | 查状态、暂停恢复、修改任务 | [`steps/manage_agent.py`](../../reme/plugins/context/steps/manage_agent.py) |
| ✓ | [主动提醒](../zh/reminder.md) · [EN](../en/reminder.md) | 接收方查待办、核对回执并确认 | [`steps/reminder.py`](../../reme/plugins/context/steps/reminder.py) |
| ✓ | [配置文件](../zh/configuration.md) · [EN](../en/configuration.md) | 预设、合并、覆盖、预检 | [`config/loader.py`](../../app/src/config/loader.py) |
| ✓ | [模型配置](../zh/model_config.md) · [EN](../en/model_config.md) | 按协议配置后端并验证实际调用 | [`builtin/config`](../../reme/builtin/config) |
| ✓ | [Skill 配置](../zh/skill_config.md) · [EN](../en/skill_config.md) | 技能来源、选择和加载时机 | [`skill_catalog/local.py`](../../reme/plugins/context/components/skill_catalog/local.py) |
| ✓ | [服务与权限](../zh/runtime.md) · [EN](../en/runtime.md) | 服务令牌、Job 可见性和文件权限 | [`tools/scope.py`](../../reme/core/tools/scope.py) |
| ✓ | [Job API](../zh/reference/jobs.md) · [EN](../en/reference/jobs.md) | 查公开命令、参数和调用前提 | [`scripts/reference.py`](../../github-pages/scripts/reference.py) |
| ✓ | [部署服务](../zh/deployment.md) · [EN](../en/deployment.md) | 持久化、容器运行、重启验证 | [`scripts/reme_container.py`](../../scripts/reme_container.py) |
| ✓ | [常见问题](../zh/troubleshooting.md) · [EN](../en/troubleshooting.md) | 按症状定位第一处故障 | [`system/health_check.py`](../../app/src/steps/system/health_check.py) |

<a id="principles"></a>

## 工作原理 · 15

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [设计与架构](../zh/architecture.md) · [EN](../en/architecture.md) | 从入口追踪到存储、区分文件与派生数据 | [`application/host.py`](../../reme/core/application/host.py) |
| ✓ | [记忆文件系统](../zh/memory_fs.md) · [EN](../en/memory_fs.md) | 解析路径、存储访问与版本检查 | [`file_system/service.py`](../../reme/plugins/file_system/components/file_system/service.py) |
| ✓ | [Shell 执行原理](../zh/shell_engine.md) · [EN](../en/shell_engine.md) | 解析、执行、管道提前结束 | [`shell/executor.py`](../../reme/plugins/file_system/components/file_system/shell/executor.py) |
| ✓ | [Python 执行原理](../zh/python_engine.md) · [EN](../en/python_engine.md) | 隔离运行、桥接文件命令、返回结果 | [`python/runner.py`](../../reme/plugins/file_system/components/file_system/python/runner.py) |
| ✓ | [Rust 引擎与 Python 接口](../zh/native_engine.md) · [EN](../en/native_engine.md) | Python 与 Rust 的分工、流协议和排查入口 | [`engine/reme_engine.pyi`](../../engine/reme_engine.pyi) |
| ✓ | [索引架构](../zh/indexes/overview.md) · [EN](../en/indexes/overview.md) | 索引输入、刷新、核对与重建 | [`index/source.py`](../../reme/plugins/file_system/components/index/source.py) |
| ✓ | [全文索引](../zh/indexes/full_text.md) · [EN](../en/indexes/full_text.md) | 分词、候选排序、回读正文 | [`fulltext/search.rs`](../../engine/src/fulltext/search.rs) |
| ✓ | [标签索引](../zh/indexes/tags.md) · [EN](../en/indexes/tags.md) | 规范化标签、交并集和计数 | [`tag/local.py`](../../reme/plugins/file_system/components/index/tag/local.py) |
| ✓ | [链接图索引](../zh/indexes/links.md) · [EN](../en/indexes/links.md) | 边、反向查询、深度和多起点 | [`graph/local.py`](../../reme/plugins/file_system/components/index/graph/local.py) |
| ✓ | [上下文索引](../zh/indexes/context.md) · [EN](../en/indexes/context.md) | 识别摘要、授权过滤和分页 | [`documents/summary.py`](../../reme/plugins/file_system/documents/summary.py) |
| ✓ | [记忆范围](../zh/memory.md) · [EN](../en/memory.md) | 会话、项目和全局的归属 | [`agent/project.py`](../../reme/plugins/context/components/agent/project.py) |
| ✓ | [数据采集](../zh/data_collection.md) · [EN](../en/data_collection.md) | 轮次边界、资源落盘与游标恢复 | [`harness/journal.py`](../../reme/plugins/context/components/connector/harness/journal.py) |
| ✓ | [消息与调度](../zh/inbox_scheduling.md) · [EN](../en/inbox_scheduling.md) | 分发、唤醒、批次和确认 | [`inbox/batch.py`](../../reme/plugins/context/components/inbox/batch.py) |
| ✓ | [Context Agent](../zh/context_agent.md) · [EN](../en/context_agent.md) | 任务、授权、读写与失败重试 | [`agent/run.py`](../../reme/plugins/context/components/agent/run.py) |
| ✓ | [主动感知与提醒](../zh/proactive.md) · [EN](../en/proactive.md) | 发送方判断、去重和提醒状态 | [`inbox/reminder.py`](../../reme/plugins/context/components/inbox/reminder.py) |

<a id="developers"></a>

## 开发者 · 13

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [开发者导览](../zh/developers.md) · [EN](../en/developers.md) | 判断应改配置、插件、应用还是引擎 | [`core/application`](../../reme/core/application) |
| ✓ | [跑通第一个插件](../zh/plugins/index.md) · [EN](../en/plugins/index.md) | 安装、发现、离线验证、停用 | [`auto-finance/finance.yaml`](../../plugins/auto-finance/finance.yaml) |
| ✓ | [插件清单与配置](../zh/plugins/manifest.md) · [EN](../en/plugins/manifest.md) | 入口、清单、依赖与覆盖 | [`src/plugin`](../../app/src/plugin) |
| ✓ | [自定义 Job 与 Step](../zh/plugins/job_step.md) · [EN](../en/plugins/job_step.md) | 请求校验、Step、Job 和调用 | [`jobs/job.py`](../../app/src/jobs/job.py) |
| ✓ | [接入存储后端](../zh/plugins/storage_backend.md) · [EN](../en/plugins/storage_backend.md) | 只读后端、挂载与写入约束 | [`storage/base.py`](../../reme/plugins/file_system/components/storage/base.py) |
| ✓ | [接入新 Harness](../zh/plugins/harness_connector.md) · [EN](../en/plugins/harness_connector.md) | 日志转轮次、重放与续读 | [`harness/base_jsonl.py`](../../reme/plugins/context/components/connector/harness/base_jsonl.py) |
| ✓ | [领域 Context Agent](../zh/plugins/domain_context_agent.md) · [EN](../en/plugins/domain_context_agent.md) | 业务事件、收件箱、领域任务和去重 | [`agent/context.py`](../../reme/plugins/context/components/agent/context.py) |
| ✓ | [HTTP 与 WebSocket 路由](../zh/routes.md) · [EN](../en/routes.md) | 固定路由、调用者、HTTP 与双向消息 | [`config/routes.py`](../../app/src/config/routes.py) |
| ✓ | [AgentWrapper 会话与回复](../zh/agent_wrapper.md) · [EN](../en/agent_wrapper.md) | 角色、工具、会话归属、流式回复协议 | [`schema/agent.py`](../../app/src/schema/agent.py) |
| ✓ | [插件测试与打包](../zh/plugins/testing.md) · [EN](../en/plugins/testing.md) | 验证输入、构建 wheel、仓库外安装 | [`auto-finance/tests`](../../plugins/auto-finance/tests) |
| ✓ | [Auto Finance](../../plugins/auto-finance/README.md) · [EN](../en/plugins/auto-finance.md) | 独立运行、来源和提醒的完整示例 | [`reme_auto_finance/plugin.yaml`](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) |
| ✓ | [项目 README](../../README_ZH.md) · [EN](../../README.md) | 仓库入口与最小会话示例 | [`README_ZH.md`](../../README_ZH.md) |
| ✓ | [贡献指南](../../CONTRIBUTING_ZH.md) · [EN](../../CONTRIBUTING.md) | 环境、测试、提交检查 | [`CONTRIBUTING_ZH.md`](../../CONTRIBUTING_ZH.md) |

<a id="prompts"></a>

## 提示词 · 2

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [智能体与工具](../../github-pages/scripts/reference.py) · [双语界面](../.vitepress/theme/AgentExplorer.vue) | 按角色查看任务、系统提示词和工具变体 | [`scripts/agent-reference.mjs`](../../github-pages/scripts/agent-reference.mjs) |
| ✓ | [Skill 原文](../../github-pages/scripts/agent-reference.mjs) · [双语导出](../../github-pages/scripts/reference.py) | 检查随包分发的技能正文和元数据 | [`builtin/skills`](../../reme/builtin/skills) |

<a id="research"></a>

## 评测与研究 · 10

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [评测与论文总览](../zh/research.md) · [EN](../en/research.md) | 按指标选择实验，区分历史与当前实现 | [实验目录](https://github.com/agentscope-ai/ReMe/tree/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark) |
| ✓ | [Remember Me, Refine Me](../zh/papers/reme.md) · [EN](../en/papers/reme.md) | 经验提取、复用与对照 | [`procedural_summarizer.py`](https://github.com/agentscope-ai/ReMe/blob/20b37414cbb0e0dde9a38d08f2aa59edc5af0515/reme/memory/vector_based/procedural/procedural_summarizer.py) |
| ✓ | [ExpG](../zh/papers/expg.md) · [EN](../en/papers/expg.md) | 从错误轨迹归纳经验 | [`README.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/toolmemory/README.md) |
| ✓ | [HoMe](../zh/papers/home.md) · [EN](../en/papers/home.md) | 优化过程、得分与成本 | [`README.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/plugins/home/README.md) |
| ✓ | [LongMemEval](../zh/benchmarks/longmemeval.md) · [EN](../en/benchmarks/longmemeval.md) | 切分评测阶段与评分口径 | [`README_ZH.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/longmemeval/README_ZH.md) |
| ✓ | [BEAM](../zh/benchmarks/beam.md) · [EN](../en/benchmarks/beam.md) | 区分上下文长度和模型预算 | [`README_ZH.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/beam/README_ZH.md) |
| ✓ | [MemLens](../zh/benchmarks/memlens.md) · [EN](../en/benchmarks/memlens.md) | 区分有效样本与语义评分 | [`README_ZH.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/memlens/README_ZH.md) |
| ✓ | [MobileMem-Omni](../zh/benchmarks/mobilemem.md) · [EN](../en/benchmarks/mobilemem.md) | 多模态输入、缺失结果与分母 | [`README_ZH.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/benchmark/mobilemem/README_ZH.md) |
| ✓ | [π-Bench](../zh/benchmarks/pibench.md) · [EN](../en/benchmarks/pibench.md) | 交互流程与两种评分 | [`README.md`](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/README.md) |
| ✓ | [Shell 性能评测](../../benchmark/performance/README_ZH.md) · [EN](../../benchmark/performance/README.md) | 结果一致性、时间和复现环境 | [`performance/run.sh`](../../benchmark/performance/run.sh) |

<a id="blog"></a>

## 博客 · 2

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [文章列表](../zh/blog/index.md) · [EN](../en/blog/index.md) | 文章目录与阅读入口 | [文章路由](../.vitepress/routes.mjs) |
| ✓ | [ReMe 5](../zh/blog/reme5.md) · [EN](../en/blog/reme5.md) | 从重复投递事件看决定如何随证据更新 | [演示数据](../zh/quick_start.md#summary) |
