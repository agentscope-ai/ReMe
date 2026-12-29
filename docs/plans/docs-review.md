# ReMe 双语文档逐篇核对表

按[站点导航](../.vitepress/routes.mjs)排列。每行对应同一篇文章的两种语言。入口列指向实际维护的文件或生成器。研究文章的历史实现见文内固定提交。

首页和访问统计独立于内容导航。首页示例取自安装与记忆练习，统计页由 [TrafficPage](../.vitepress/theme/TrafficPage.vue) 渲染。内部计划不发布。

## 快速开始 · 5

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| ✓ | [认识 ReMe](../../docs/zh/introduction.md) · [EN](../../docs/en/introduction.md) | 从共享文件、采集范围选练习 | [`application/host.py`](../../reme/core/application/host.py) |
| ✓ | [安装与启动](../../docs/zh/installation.md) · [EN](../../docs/en/installation.md) | 安装、选择启动方式、检查服务 | [`pyproject.toml`](../../pyproject.toml) |
| ✓ | [体验记忆](../../docs/zh/quick_start.md) · [EN](../../docs/en/quick_start.md) | 两份笔记、两项待办、一条可回查的决定 | [`steps/list_context.py`](../../reme/plugins/file_system/steps/list_context.py) |
| ✓ | [接入你的 Agent](../../docs/zh/quick_start_agent.md) · [EN](../../docs/en/quick_start_agent.md) | 手动验证、按客户端安装 Skill、开新会话读回原文 | [`reme-cli/SKILL.md`](../../reme/builtin/skills/reme-cli/SKILL.md) |
| ✓ | [体验上下文](../../docs/zh/quick_start_context.md) · [EN](../../docs/en/quick_start_context.md) | 选择模型和日志、用同一会话核对前后结论 | [`config/default.yaml`](../../reme/builtin/config/default.yaml) |

## 使用手册 · 22

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [使用导览](../../docs/zh/guide.md) · [EN](../../docs/en/guide.md) | 按任务和客户端进入手册 | [`reme/__main__.py`](../../reme/__main__.py) |
| 待核 | [CLI](../../docs/zh/integration.md) · [EN](../../docs/en/integration.md) | 连接、传参、读取结果、传输本地文件 | [`services/cli.py`](../../app/src/services/cli.py) |
| 待核 | [HTTP API](../../docs/zh/http_api.md) · [EN](../../docs/en/http_api.md) | 请求、错误、SSE 和文件传输 | [`services/http.py`](../../app/src/services/http.py) |
| 待核 | [MCP](../../docs/zh/mcp.md) · [EN](../../docs/en/mcp.md) | 连接、发现工具、核对可见范围 | [`services/mcp.py`](../../app/src/services/mcp.py) |
| 待核 | [嵌入 Python 应用](../../docs/zh/embedding.md) · [EN](../../docs/en/embedding.md) | 在独立工作区调用 Job、消费流、关闭应用 | [`core/application.py`](../../app/src/core/application.py) |
| 待核 | [工作区与存储](../../docs/zh/file_system.md) · [EN](../../docs/en/file_system.md) | 选择存储、理解路径、处理并发写入 | [`components/storage`](../../reme/plugins/file_system/components/storage) |
| 待核 | [读写笔记](../../docs/zh/memory_files.md) · [EN](../../docs/en/memory_files.md) | 从草稿到补丁、文件头和改名 | [`steps/update_frontmatter.py`](../../reme/plugins/file_system/steps/update_frontmatter.py) |
| 待核 | [搜索笔记](../../docs/zh/memory_search.md) · [EN](../../docs/en/memory_search.md) | 用关键词、标签和引用定位笔记 | [`steps/search.py`](../../reme/plugins/file_system/steps/search.py) |
| 待核 | [Shell](../../docs/zh/shell.md) · [EN](../../docs/en/shell.md) | 命令、管道、退出状态与限额 | [`shell/registry.py`](../../reme/plugins/file_system/components/file_system/shell/registry.py) |
| 待核 | [Python CodeAct](../../docs/zh/python.md) · [EN](../../docs/en/python.md) | 脚本中的文件操作、输出与错误处理 | [`python/sdk.py`](../../reme/plugins/file_system/components/file_system/python/sdk.py) |
| 待核 | [查询摘要](../../docs/zh/context.md) · [EN](../../docs/en/context.md) | 按范围、标识和页码读取已有摘要 | [`steps/list_context.py`](../../reme/plugins/file_system/steps/list_context.py) |
| 待核 | [采集会话](../../docs/zh/connector.md) · [EN](../../docs/en/connector.md) | 启用来源、核对进度、导入历史、清理副本 | [`connector/harness`](../../reme/plugins/context/components/connector/harness) |
| 待核 | [绑定项目目录](../../docs/zh/project_memory.md) · [EN](../../docs/en/project_memory.md) | 绑定和移动目录、验证项目匹配 | [`steps/manage_project.py`](../../reme/plugins/context/steps/manage_project.py) |
| 待核 | [管理后台助手](../../docs/zh/manage_agent.md) · [EN](../../docs/en/manage_agent.md) | 查状态、暂停恢复、修改任务 | [`steps/manage_agent.py`](../../reme/plugins/context/steps/manage_agent.py) |
| 待核 | [主动提醒](../../docs/zh/reminder.md) · [EN](../../docs/en/reminder.md) | 接收方查待办、核对回执并确认 | [`steps/reminder.py`](../../reme/plugins/context/steps/reminder.py) |
| 待核 | [配置文件](../../docs/zh/configuration.md) · [EN](../../docs/en/configuration.md) | 预设、合并、覆盖、预检 | [`config/loader.py`](../../app/src/config/loader.py) |
| 待核 | [模型配置](../../docs/zh/model_config.md) · [EN](../../docs/en/model_config.md) | 按协议配置后端并验证实际调用 | [`builtin/config`](../../reme/builtin/config) |
| 待核 | [Skill 配置](../../docs/zh/skill_config.md) · [EN](../../docs/en/skill_config.md) | 技能来源、选择和加载时机 | [`skill_catalog/local.py`](../../reme/plugins/context/components/skill_catalog/local.py) |
| 待核 | [服务与权限](../../docs/zh/runtime.md) · [EN](../../docs/en/runtime.md) | 服务令牌、Job 可见性和文件权限 | [`tools/scope.py`](../../reme/core/tools/scope.py) |
| 待核 | [Job API](../../docs/zh/reference/jobs.md) · [EN](../../docs/en/reference/jobs.md) | 查公开命令、参数和调用前提 | [`scripts/reference.py`](../../github-pages/scripts/reference.py) |
| 待核 | [部署服务](../../docs/zh/deployment.md) · [EN](../../docs/en/deployment.md) | 持久化、容器运行、重启验证 | [`scripts/reme_container.py`](../../scripts/reme_container.py) |
| 待核 | [常见问题](../../docs/zh/troubleshooting.md) · [EN](../../docs/en/troubleshooting.md) | 按症状定位第一处故障 | [`system/health_check.py`](../../app/src/steps/system/health_check.py) |

## 工作原理 · 15

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [设计与架构](../../docs/zh/architecture.md) · [EN](../../docs/en/architecture.md) | 从入口追踪到存储、区分文件与派生数据 | [`application/host.py`](../../reme/core/application/host.py) |
| 待核 | [记忆文件系统](../../docs/zh/memory_fs.md) · [EN](../../docs/en/memory_fs.md) | 解析路径、存储访问与版本检查 | [`file_system/service.py`](../../reme/plugins/file_system/components/file_system/service.py) |
| 待核 | [Shell 执行原理](../../docs/zh/shell_engine.md) · [EN](../../docs/en/shell_engine.md) | 解析、执行、管道提前结束 | [`shell/executor.py`](../../reme/plugins/file_system/components/file_system/shell/executor.py) |
| 待核 | [Python 执行原理](../../docs/zh/python_engine.md) · [EN](../../docs/en/python_engine.md) | 隔离运行、桥接文件命令、返回结果 | [`python/runner.py`](../../reme/plugins/file_system/components/file_system/python/runner.py) |
| 待核 | [Rust 引擎与 Python 接口](../../docs/zh/native_engine.md) · [EN](../../docs/en/native_engine.md) | Python 与 Rust 的分工、流协议和排查入口 | [`engine/reme_engine.pyi`](../../engine/reme_engine.pyi) |
| 待核 | [索引架构](../../docs/zh/indexes/overview.md) · [EN](../../docs/en/indexes/overview.md) | 索引输入、刷新、核对与重建 | [`index/source.py`](../../reme/plugins/file_system/components/index/source.py) |
| 待核 | [全文索引](../../docs/zh/indexes/full_text.md) · [EN](../../docs/en/indexes/full_text.md) | 分词、候选排序、回读正文 | [`fulltext/search.rs`](../../engine/src/fulltext/search.rs) |
| 待核 | [标签索引](../../docs/zh/indexes/tags.md) · [EN](../../docs/en/indexes/tags.md) | 规范化标签、交并集和计数 | [`tag/local.py`](../../reme/plugins/file_system/components/index/tag/local.py) |
| 待核 | [链接图索引](../../docs/zh/indexes/links.md) · [EN](../../docs/en/indexes/links.md) | 边、反向查询、深度和多起点 | [`graph/local.py`](../../reme/plugins/file_system/components/index/graph/local.py) |
| 待核 | [上下文索引](../../docs/zh/indexes/context.md) · [EN](../../docs/en/indexes/context.md) | 识别摘要、授权过滤和分页 | [`documents/summary.py`](../../reme/plugins/file_system/documents/summary.py) |
| 待核 | [记忆范围](../../docs/zh/memory.md) · [EN](../../docs/en/memory.md) | 会话、项目和全局的归属 | [`agent/project.py`](../../reme/plugins/context/components/agent/project.py) |
| 待核 | [数据采集](../../docs/zh/data_collection.md) · [EN](../../docs/en/data_collection.md) | 轮次边界、资源落盘与游标恢复 | [`harness/journal.py`](../../reme/plugins/context/components/connector/harness/journal.py) |
| 待核 | [消息与调度](../../docs/zh/inbox_scheduling.md) · [EN](../../docs/en/inbox_scheduling.md) | 分发、唤醒、批次和确认 | [`inbox/batch.py`](../../reme/plugins/context/components/inbox/batch.py) |
| 待核 | [Context Agent](../../docs/zh/context_agent.md) · [EN](../../docs/en/context_agent.md) | 任务、授权、读写与失败重试 | [`agent/run.py`](../../reme/plugins/context/components/agent/run.py) |
| 待核 | [主动感知与提醒](../../docs/zh/proactive.md) · [EN](../../docs/en/proactive.md) | 发送方判断、去重和提醒状态 | [`inbox/reminder.py`](../../reme/plugins/context/components/inbox/reminder.py) |

## 开发者 · 13

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [开发者导览](../../docs/zh/developers.md) · [EN](../../docs/en/developers.md) | 判断应改配置、插件、应用还是引擎 | [`core/application`](../../reme/core/application) |
| 待核 | [跑通第一个插件](../../docs/zh/plugins/index.md) · [EN](../../docs/en/plugins/index.md) | 安装、发现、离线验证、停用 | [`auto-finance/finance.yaml`](../../plugins/auto-finance/finance.yaml) |
| 待核 | [插件清单与配置](../../docs/zh/plugins/manifest.md) · [EN](../../docs/en/plugins/manifest.md) | 入口、清单、依赖与覆盖 | [`src/plugin`](../../app/src/plugin) |
| 待核 | [自定义 Job 与 Step](../../docs/zh/plugins/job_step.md) · [EN](../../docs/en/plugins/job_step.md) | 请求校验、Step、Job 和调用 | [`jobs/job.py`](../../app/src/jobs/job.py) |
| 待核 | [接入存储后端](../../docs/zh/plugins/storage_backend.md) · [EN](../../docs/en/plugins/storage_backend.md) | 只读后端、挂载与写入约束 | [`storage/base.py`](../../reme/plugins/file_system/components/storage/base.py) |
| 待核 | [接入新 Harness](../../docs/zh/plugins/harness_connector.md) · [EN](../../docs/en/plugins/harness_connector.md) | 日志转轮次、重放与续读 | [`harness/base_jsonl.py`](../../reme/plugins/context/components/connector/harness/base_jsonl.py) |
| 待核 | [领域 Context Agent](../../docs/zh/plugins/domain_context_agent.md) · [EN](../../docs/en/plugins/domain_context_agent.md) | 业务事件、收件箱、领域任务和去重 | [`agent/context.py`](../../reme/plugins/context/components/agent/context.py) |
| 待核 | [HTTP 与 WebSocket 路由](../../docs/zh/routes.md) · [EN](../../docs/en/routes.md) | 固定路由、调用者、HTTP 与双向消息 | [`config/routes.py`](../../app/src/config/routes.py) |
| 待核 | [AgentWrapper 会话与回复](../../docs/zh/agent_wrapper.md) · [EN](../../docs/en/agent_wrapper.md) | 角色、工具、会话归属、流式回复协议 | [`schema/agent.py`](../../app/src/schema/agent.py) |
| 待核 | [插件测试与打包](../../docs/zh/plugins/testing.md) · [EN](../../docs/en/plugins/testing.md) | 验证输入、构建 wheel、仓库外安装 | [`auto-finance/tests`](../../plugins/auto-finance/tests) |
| 待核 | [Auto Finance](../../plugins/auto-finance/README.md) · [EN](../../docs/en/plugins/auto-finance.md) | 独立运行、来源和提醒的完整示例 | [`reme_auto_finance/plugin.yaml`](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) |
| 待核 | [项目 README](../../README_ZH.md) · [EN](../../README.md) | 仓库入口与最小会话示例 | [`README_ZH.md`](../../README_ZH.md) |
| 待核 | [贡献指南](../../CONTRIBUTING_ZH.md) · [EN](../../CONTRIBUTING.md) | 环境、测试、提交检查 | [`CONTRIBUTING_ZH.md`](../../CONTRIBUTING_ZH.md) |

## 提示词 · 2

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [智能体与工具](../../github-pages/scripts/reference.py) · [EN](../../github-pages/scripts/reference.py) | 按角色查看任务、系统提示词和工具变体 | [`scripts/agent-reference.mjs`](../../github-pages/scripts/agent-reference.mjs) |
| 待核 | [Skill 原文](../../github-pages/scripts/reference.py) · [EN](../../github-pages/scripts/reference.py) | 检查随包分发的技能正文和元数据 | [`builtin/skills`](../../reme/builtin/skills) |

## 评测与研究 · 10

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [评测与论文总览](../../docs/zh/research.md) · [EN](../../docs/en/research.md) | 按指标选择实验，区分历史与当前实现 | [`zh/research.md`](../../docs/zh/research.md) |
| 待核 | [Remember Me, Refine Me](../../docs/zh/papers/reme.md) · [EN](../../docs/en/papers/reme.md) | 经验提取、复用与对照 | [`papers/reme.md`](../../docs/zh/papers/reme.md) |
| 待核 | [ExpG](../../docs/zh/papers/expg.md) · [EN](../../docs/en/papers/expg.md) | 从错误轨迹归纳经验 | [`papers/expg.md`](../../docs/zh/papers/expg.md) |
| 待核 | [HoMe](../../docs/zh/papers/home.md) · [EN](../../docs/en/papers/home.md) | 优化过程、得分与成本 | [`papers/home.md`](../../docs/zh/papers/home.md) |
| 待核 | [LongMemEval](../../docs/zh/benchmarks/longmemeval.md) · [EN](../../docs/en/benchmarks/longmemeval.md) | 切分评测阶段与评分口径 | [`benchmarks/longmemeval.md`](../../docs/zh/benchmarks/longmemeval.md) |
| 待核 | [BEAM](../../docs/zh/benchmarks/beam.md) · [EN](../../docs/en/benchmarks/beam.md) | 区分上下文长度和模型预算 | [`benchmarks/beam.md`](../../docs/zh/benchmarks/beam.md) |
| 待核 | [MemLens](../../docs/zh/benchmarks/memlens.md) · [EN](../../docs/en/benchmarks/memlens.md) | 区分有效样本与语义评分 | [`benchmarks/memlens.md`](../../docs/zh/benchmarks/memlens.md) |
| 待核 | [MobileMem-Omni](../../docs/zh/benchmarks/mobilemem.md) · [EN](../../docs/en/benchmarks/mobilemem.md) | 多模态输入、缺失结果与分母 | [`benchmarks/mobilemem.md`](../../docs/zh/benchmarks/mobilemem.md) |
| 待核 | [π-Bench](../../docs/zh/benchmarks/pibench.md) · [EN](../../docs/en/benchmarks/pibench.md) | 交互流程与两种评分 | [`benchmarks/pibench.md`](../../docs/zh/benchmarks/pibench.md) |
| 待核 | [Shell 性能评测](../../benchmark/performance/README_ZH.md) · [EN](../../benchmark/performance/README.md) | 结果一致性、时间和复现环境 | [`performance/run.sh`](../../benchmark/performance/run.sh) |

## 博客 · 2

| 核对 | 文章 | 本页负责 | 实现或资料 |
| --- | --- | --- | --- |
| 待核 | [文章列表](../../docs/zh/blog/index.md) · [EN](../../docs/en/blog/index.md) | 文章目录与阅读入口 | [`blog/index.md`](../../docs/zh/blog/index.md) |
| 待核 | [ReMe 5](../../docs/zh/blog/reme5.md) · [EN](../../docs/en/blog/reme5.md) | 从重复投递事件看决定如何随证据更新 | [`blog/reme5.md`](../../docs/zh/blog/reme5.md) |
