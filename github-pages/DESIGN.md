# ReMe 5 · 产品首页与文档设计

**修订计划 · 以当前工作区配置与实现为准**　[产品定位](#philosophy) · [读者路径](#journey) · [文档地图](#docs) · [首页分镜](#home) · [配图](#figures) · [实施与验收](#delivery)

ReMe 如何从记忆基础设施发展为上下文层，让 Agent 知道发生了什么、哪些结论还适用、下一步该做什么？

### 修订顺序

1. **核对实现。** 从两个预设出发，追踪授权文件操作、会话采集、收件箱引用、概览身份、索引查询及提醒。只把代码和公开契约中存在的对象画成系统组件。
2. **分开两条路径。** 文件示例用明确创建的 `project/mailer/mon.md` 与 `project/mailer/tue.md`。上下文示例使用配置后的项目、会话与全局概览。两条路径可以独立学习。
3. **统一首页与文档。** 修改中英文 README、快速开始、工具指南、博客、站点组件和生成脚本。项目按名称分目录。普通 Markdown 文件名由用户选择，路径示例不能被误解为系统特殊文件。
4. **按真实数据流改图。** 讲文件时只展示示例中存在的笔记，讲查询时展示 `list_context` 返回的 `summary` 和 `path`。移除把两个客户端串成固定流程的图。
5. **验收。** 在新工作区跑命令，对照输出、路径和磁盘状态。验证未配置项目、只有会话活动、已有概览三种情况。扫描生成站点与源文件，检查 SVG 和双语页面。

<a id="philosophy"></a>

## 1. 设计哲学和证据

**从记忆基础设施到上下文层。** ReMe 用本地文件保存记忆。Context Agent 对照授权范围内的新信息和历史记录，更新可供其他 Agent 查询的摘要。

| 用户可以依靠什么 | 实现依据 | 表达边界 |
| --- | --- | --- |
| 人和 Agent 都能检查原文 | `reme/builtin/config/file_system.yaml`、`reme/components/index/` | Markdown 正文、frontmatter 与链接保存在文件里。关键词、标签和链接索引可以重建。不要把工作区当作可删除的缓存。 |
| 工具沿用熟悉的操作方式 | `reme/steps/file_system/_base.py`、`reme/components/file_system/`、`rust/src/` | Shell 支持一部分命令，每次调用独立。Python 通过沙箱里的 reme 对象读写。路径授权、后端读写与内容处理各有边界。 |
| 上下文有来源和适用范围 | `reme/builtin/config/default.yaml`、`reme/schema/context.py`、`reme/components/index/context/local.py` | 普通笔记走 search，四个范围的摘要走 list_context。 |
| 用户决定什么时候打扰自己 | `reme/components/inbox/reme_inbox.py`、`plugins/auto-finance/` | 授权 Agent 可以写提醒，个人助手负责实际送达。Auto Finance 为可选插件。 |
| 一套接口支持不同接入方式 | `reme/core/job_scope.py`、`reme/services/`、`reme/builtin/config/` | CLI、HTTP 和 MCP 复用 Job，能调用哪些取决于服务和权限。传输和内部任务有各自限制。 |

### 两个层次共用一个工作区

**ReMe File System** 负责保存和操作记忆。Memory as File 意味着结论可以落成有路径的 Markdown，正文写依据和条件，frontmatter 写描述和标签。File as Memory 意味着已有 Markdown 放入可索引目录后，Agent 可以按内容、标签或链接重新找到它。默认本地存储，可另配 SSH、SFTP 或 SQLite。

**Unified Context Layer** 负责从获准处理的会话中整理出下一次工作能用的信息。统一指向同一工作区和查询入口。每个调用者仍受权限限制。使用外部模型时，选中的内容会交给模型处理，配置页要在启动命令前写清楚这一点。

```text
文件路径     CLI / HTTP / MCP → Job → Step → FileSystem → Storage
                                        └→ 授权内容交给引擎处理

会话路径     Codex / Claude Code → Watcher → resource/ 中的消息记录
                                           └→ 完整轮次的引用 → 各自的 Inbox
                                                              ↓
               list_context ← 上下文索引 ← SUMMARY.md ← Context Agent
                                                     ↘ 有权限时可写提醒
```

| 想解决的问题 | 优先使用 | 读者要看到的边界 |
| --- | --- | --- |
| 已知路径，找一条原话 | `shell` 的 `cat` 或 `grep -n` | 行号随文件内容变化，复核时注意版本 |
| 对多份文件去重、汇总并写回 | `python` 和预置的 `reme` 对象 | 限定在沙箱和授权路径中。介绍结果大小和覆盖保护 |
| 记得主题，忘了文件名 | `search`、`list_tags`、`traverse` | BM25 排名、标签和链接图对应三种检索方式。索引刷新有延迟 |
| 想知道项目决定、最近会话或长期偏好 | `list_context` | 直接读摘要，按返回的目录查主题。未生成摘要的会话不出现在列表中 |
| 某项变化需要人介入 | `manage_reminder` | 去重、撤回、接收方已读属于收件箱。聊天或系统通知由个人助手负责 |

实现入口见 [文件预设](../reme/builtin/config/file_system.yaml)、[默认预设](../reme/builtin/config/default.yaml)、[文件系统](../reme/components/file_system/)、[会话记录](../reme/components/connector/harness/journal.py) 和 [上下文索引](../reme/components/index/context/local.py)。

<a id="journey"></a>

## 2. 两条可以分别验证的路径

### 手动读写项目笔记

`config=file_system` → 在 `project/mailer/` 创建两份示例笔记 → Shell 定位三行待办 → Python 统计两个不同的任务 → 读回周二笔记的第一行。统计过程只输出结果。示例无需模型，也无需绑定工作目录。

### 自动整理上下文

`default` → 授权日志目录并配置模型 → 新的已完成轮次 → `resource/<harness>/<session_id>.jsonl` 和各 Inbox 的范围引用 → Context Agent 按任务维护概览 → `list_context` 查询。`manage_agent` 将目录绑定保存在 `agents/auto-project/agent.json` 的 `projects` 字段中，按最深的匹配祖先确定归属。项目自定义任务保存在 `agents/auto-project/<项目名>/TASK.md`。单独创建同名笔记目录不会设置项目映射。

| 默认位置 | 由谁维护 | 可检查的依据 |
| --- | --- | --- |
| `session/<harness>/<session_id>/SUMMARY.md` | `auto_memory` | 会话标识、资源路径、工作目录、按 generation 记录的来源行范围 |
| `project/<项目名>/SUMMARY.md` | `auto-project` | 项目约定和已验证的进展 |
| `global/SUMMARY.md` | `auto-dream` | 全局主题与长期有效的依据 |
| `plugin/<agent_name>/SUMMARY.md` | 插件 Agent | 领域事件与影响 |

[运行时](../reme/components/context_agent/base.py)先确定记忆目录。Agent 读完本批材料后，按需创建或更新纯 Markdown 摘要。身份来自目录，主题的文件头只需描述和标签。

### 一件事在三种范围内的含义

| 范围与默认任务 | 同一示例中值得写下的内容 | 触发与读取 |
| --- | --- | --- |
| 会话 `auto_memory` | 邮件 42 在超时前已被接收，下一步复用消息 ID 验证 | 按来源与会话分组。用 `list_context type=session` 找进展 |
| 项目 `auto-project` | 团队决定验证服务端去重后再扩大重试次数 | 依据工作目录和项目映射。用 `manage_agent action=list_projects` 检查归属，再查项目 |
| 全局 `auto-dream` | 多个项目都要求报告附上原始证据 | 定期判断是否有足够的跨项目依据。单次故障不足以建立长期偏好 |

三个任务各自处理引用。图中画并列分支，避免误导读者以为每条会话都会升级为全局规则。示例结论只用于说明范围，模型实际输出会变化。

<a id="docs"></a>

## 3. 文档地图

| 阅读任务 | 入口和后续页面 | 读完可验证的结果 |
| --- | --- | --- |
| 快速开始 | introduction → installation → 从 quick_start、quick_start_agent、quick_start_context 中任选一篇 | 能从项目笔记核实原文，理解模型边界，能选择接入方式 |
| 使用手册 | guide → 按任务选择操作步骤，或选择 CLI、MCP、HTTP API | 能接入服务、核对操作结果并找到排查入口 |
| 理解设计 | architecture，串起工作区、服务和两条记忆路径 | 能从工具调用追到文件，再从概览追到证据 |
| ReMe File System | file_system → shell → python → memory_search | 能区分原文匹配、排名检索、标签和链接，处理版本冲突 |
| Unified Context Layer | connector → context_agent → memory → context → reminder | 能判断会话有没有被采集、项目是否命中、提醒谁来送达 |
| 开发扩展 | developers → plugins/ → plugins/manifest → 任选一种扩展 → plugins/testing → contributing | 根据需求选择扩展方式，验证安装包并参与贡献 |
| 运行与排障 | deployment、troubleshooting、reference/jobs | 有可执行的诊断步骤和准确的参数入口 |
| 深入阅读 | blog/、overview、GitHub | 长文、仓库介绍和代码各自有清晰入口 |

### 顶栏与侧栏

顶栏共七项。点击左上角 Logo 返回当前语言的首页。全站搜索框随导航剩余空间伸缩，桌面最宽 264px。空间不足时先收起快捷键，再收起文字，手机保留搜索图标。提示词页内切换语言时保留所选条目和段落。

<a id="site-tree"></a>

### 七个 Tab 的文档目录树

目录按[站点导航](../docs/.vitepress/config.mts)和[中文标题](../docs/.vitepress/i18n/zh.json)排列，反映当前本地构建。页面名右侧是[路由表](../docs/.vitepress/routes.mjs)中的页面标识。使用手册从 `/zh/guide` 或 `/en/guide` 进入，子页按栏目组织，例如 `/zh/guide/shell`。首页由 Logo 打开，[站点统计](../docs/zh/traffic.md)独立于七个 Tab。

```text
ReMe
├── 快速开始
│   ├── 开始使用
│   │   ├── 认识 ReMe  introduction
│   │   └── 安装与启动  installation
│   └── 动手实践
│       ├── 体验记忆  quick_start
│       ├── 接入你的 Agent  quick_start_agent
│       └── 体验上下文  quick_start_context
├── 使用手册
│   ├── 导览与接入
│   │   ├── 使用导览  guide
│   │   ├── CLI  integration
│   │   ├── MCP  mcp
│   │   └── HTTP API  http_api
│   ├── 操作记忆
│   │   ├── 工作区与存储  file_system
│   │   ├── 读写记忆文件  memory_files
│   │   ├── Shell  shell
│   │   ├── Python CodeAct  python
│   │   └── 搜索记忆  memory_search
│   ├── 使用上下文
│   │   ├── 采集会话  connector
│   │   ├── 查询上下文  context
│   │   ├── 管理项目记忆  project_memory
│   │   ├── 管理 Context Agent  manage_agent
│   │   └── 主动提醒  reminder
│   ├── 配置与参考
│   │   ├── 配置文件  configuration
│   │   ├── 模型配置  model_config
│   │   ├── Skill 配置  skill_config
│   │   ├── 服务与权限  runtime
│   │   └── Job API  reference/jobs
│   └── 部署与维护
│       ├── 部署服务  deployment
│       ├── 备份与恢复  backup
│       └── 常见问题  troubleshooting
├── 工作原理
│   ├── 整体架构
│   │   └── 设计与架构  architecture
│   ├── 记忆基础设施
│   │   ├── 记忆文件系统  memory_fs
│   │   ├── Shell 执行原理  shell_engine
│   │   └── Python 执行原理  python_engine
│   ├── 索引与检索
│   │   ├── 索引架构  indexes/overview
│   │   ├── 全文索引  indexes/full_text
│   │   ├── 标签索引  indexes/tags
│   │   ├── 链接图索引  indexes/links
│   │   └── 上下文索引  indexes/context
│   └── 上下文层
│       ├── 记忆范围  memory
│       ├── 数据采集  data_collection
│       ├── 消息与调度  inbox_scheduling
│       ├── Context Agent  context_agent
│       └── 主动感知与提醒  proactive
├── 开发者
│   ├── 开发入门
│   │   ├── 开发者导览  developers
│   │   ├── 跑通第一个插件  plugins/
│   │   └── 插件清单与配置  plugins/manifest
│   ├── 扩展能力
│   │   ├── 接入新 Harness  plugins/harness_connector
│   │   ├── 领域 Context Agent  plugins/domain_context_agent
│   │   ├── 接入存储后端  plugins/storage_backend
│   │   └── 自定义 Job 与 Step  plugins/job_step
│   ├── 测试与打包
│   │   └── 插件测试与打包  plugins/testing
│   ├── 领域示例
│   │   └── Auto Finance  plugins/auto-finance
│   └── 开源项目
│       ├── 项目 README  overview
│       └── 贡献指南  contributing
├── 提示词  prompts
│   ├── 智能体  auto_memory、auto-dream、auto-project、auto-finance
│   ├── 技能  reme-cli、reme-fs-mcp、reme-record
│   └── 工具
│       ├── 文件操作  shell、python、apply_patch、view_image、upload、download、list_frontmatter、update_frontmatter
│       ├── 索引  search、list_tags、traverse
│       ├── 管理  read_inbox、list_context、manage_agent、manage_reminder
│       └── 系统  health_check、help、version
├── 评测与研究
│   ├── 导读
│   │   └── 评测与论文总览  research
│   ├── 研究论文
│   │   ├── Remember Me, Refine Me  papers/reme
│   │   ├── ExpG  papers/expg
│   │   └── HoMe  papers/home
│   ├── 长期记忆与长对话
│   │   ├── LongMemEval  benchmarks/longmemeval
│   │   └── BEAM  benchmarks/beam
│   ├── 多模态记忆
│   │   ├── MemLens  benchmarks/memlens
│   │   └── MobileMem-Omni  benchmarks/mobilemem
│   ├── 主动助手
│   │   └── π-Bench  benchmarks/pibench
│   └── 文件系统性能
│       └── Shell 性能评测  performance
└── 博客  blog/
    └── ReMe 5：从记忆基础设施到上下文层  blog/reme5
```

**维护说明**

- 快速开始、使用手册、工作原理、开发者分别有 5、22、14、11 个页面。使用手册的 `reference/jobs` 由 Job 配置生成。[自定义项目整理任务](../docs/zh/context_agent.md#project-task)和[配置 Skill](../docs/zh/configuration.md#skills)是已有页面的章节。
- 提示词的 `prompts` 和 `reference/skills` 共用[交互浏览器](../docs/.vitepress/theme/AgentExplorer.vue)。树中列出当前的智能体、技能和工具，选择条目时通过页内锚点定位。
- 评测与研究共 10 页。[总览](../docs/zh/research.md)链接到 3 篇论文、5 项历史评测和 [Shell 实测](../benchmark/performance/README_ZH.md)。博客从[文章列表](../docs/zh/blog/index.md)进入正文，不另设侧栏。
- [目录讨论稿](./DOCS_DISCUSSION.md)按 Tab 记录每篇的写作重点和候选标题。候选改名、拆页和新增内容在确定后再同步到导航和本树。

Tool 按用途分组，默认展开文件操作。各组独立折叠，跳转时自动展开当前工具所在组。同组图标使用同一颜色，图形表示具体操作。

提示词页按版本切换完整正文。动态工具按模板中各个行首标签首次出现的顺序生成标签页，每一版保留公共行和该标签的内容。例如提醒工具可选「接收方」「发送方」。Shell 和 Python 使用固定的 Job 说明。「原始模板」保留所有标签，静态工具只显示「说明」。预览、源码和复制都对应当前标签页。目录只列出当前正文中的一级、二级标题。

「参数」从 Job 的参数定义生成表格，在窄屏上按字段分组。有条件必填项时可以按操作查看，嵌套字段按需展开。复制 JSON 会复制完整的 Job 参数定义。

文档和提示词页共用自适应页边距。VitePress 负责收起侧栏和页内目录，正文按剩余空间伸缩。含图示、表格或代码块的文档可用更宽的版面，纯文字页限制行长。文档标题首行与右侧的「复制 Markdown」按钮垂直居中。手机上按钮只显示图标，长代码和宽表格只在自身区域内横向滚动。

每篇指南保留一个正式路径，中英共享一份分组定义。站点统计是独立仪表盘。点击顶栏的语言图标可直接切换当前页面的中英文版本。桌面和手机共用同一个入口。教程交代前提、输入、可观察结果和下一步，诊断页用「现象 → 检查 → 处理」。两种语言中的示例和路径必须一致。

### 内容如何维护

| 内容 | 唯一维护位置 | 站点使用方式 |
| --- | --- | --- |
| 界面与生成页文案 | [中文](../docs/.vitepress/i18n/zh.json) 与 [英文](../docs/.vitepress/i18n/en.json) | 导航、搜索、首页、提示词和 Job 参考页共用。构建时检查缺失或空白的文案和不匹配的占位符 |
| 教程、概念、排障、博客 | [中文](../docs/zh/) 与 [英文](../docs/en/) 中相同的相对路径 | 作为正文和搜索内容。快速开始的三组命令与输出同时供首页演示使用 |
| Job 参数与内置 Skill | [配置](../reme/builtin/config/) 与 [Skills](../reme/builtin/skills/) | 构建时生成参考页，手写指南只解释选用方法、限制和结果 |
| 插件与仓库说明 | 各自的 README 或对应语言指南 | 构建时映射进站点，编辑入口指向原文件 |
| 布局与导航 | [VitePress](../docs/.vitepress/) | 首页使用全宽布局。文档沿用侧栏、页内目录、全文搜索与原文链接 |
| 站点产物 | [生成脚本](scripts/generate-content.mjs) → `.generated/site` → `dist` | 两个目录随时可以重建，避免直接编辑 |

**正文结构**。教程从要完成的事开始，依次交代前提、命令、标明的输出、如何验证和失败时去哪看。概念页先用一个具体问题引出图，再解释权衡和实现边界。运行参考保留精确标识符。示例共用 `mailer`、`mail-42` 和同一组文件名。中文解释和英文界面标签保持对应。

**页面分工**。`introduction` 介绍从记忆基础设施到上下文层的演进，用邮件重试解释证据如何改变结论，`architecture` 讲组件关系与数据归属，`quick_start` 演示如何从两份笔记提取证据、写入并读回项目摘要。采集页讲日志与游标，Agent 页讲任务和确认，记忆页讲范围，查询页讲如何筛选和核实，提醒页讲谁应采取行动。博客保留完整故事，参考页便于按名称查阅。

<a id="home"></a>

## 4. 首页分镜与视觉

首页按读者理解产品的顺序组织。读者留在首页就能看清一个决定怎样随证据变化、如何核对原文、不同 Agent 能做什么。子文档提供进一步的操作步骤。

| 滚动顺序 | 读者看到什么 | 可以做什么 |
| --- | --- | --- |
| ① 从记忆基础设施到上下文层 | 左侧是 ReMe 5、标题、简介与 GitHub 统计，右侧是展开的书页和 ReMe 标志 | 「查看示例」在页内跳到上下文演示，「快速开始」首屏可选体验记忆、接入你的 Agent 或体验上下文 |
| ② Context Layer | 以 42 号邮件重复送达为例，展示原来的计划、新证据、修订后的判断和下一步 | 切换项目决策、会话进展、个人偏好、领域事件。卡片底部直接显示摘要路径和查询命令，可复制当前命令或点击「体验上下文」进入教程 |
| ③ Memory Infrastructure | 回到同一个邮件项目，用多行 Shell 脚本核对两天的笔记，再用 Python 去重 | 切换「读原文、找待办、去重」，看到原始记录、三条匹配和两项不同的任务 |
| ④ Agent Integrations | 编程助手补齐测试，个人助手准备周报，领域 Agent 跟踪日历变化 | 按场景了解接入方式，进入快速开始或 GitHub 仓库 |

能力图左右各四个入口，中英文页面共用英文能力名。左侧从上到下是 Markdown Memory、Linux-style Shell、Python CodeAct、Memory Search。右侧是 Session Capture、Context Agent、Context Query、Reminders。Linux-style Shell 指 ReMe 支持的命令与管道语法，脚本由虚拟 Shell 执行。连线表示能力归属，动画可暂停，并跟随系统的减少动态效果设置。

### 排版和交互规则

- 桌面首屏宽度上限为 1250px，后续内容宽度上限为 1140px。品牌图可铺满视口，正文回到适合连续阅读的行宽。主标题随屏宽变化，正文段落、按钮、命令行保持清晰的字号层次。
- 浅色以白和雾灰分段，深色以近黑和深灰分段。青蓝渐变只强调标题关键词与品牌，代码保留等宽字体。避免让所有段落都带背景框。
- 手机先读标题与操作，再看示例。保留八个触控入口，标题不截断。首页终端直接展示多行脚本，窄屏自动换行，复制保留原始缩进和换行。
- 演示由用户主动切换，切换后焦点留在原按钮，选中态可由读屏软件识别。关闭图片预览后焦点回到原处。无脚本时仍可通过普通链接进入教程。
- 首页不请求本地服务、不读取真实会话、不加载远端视频。首页演示使用构建时校验的样例，帮助首次访问者安全理解产品。

<a id="figures"></a>

## 5. SVG 图示清单

视觉基准为 [透明动画总览](../docs/figure/reme-overview-animated.svg)。18 张独立技术图共用[绘图脚本](./scripts/figures.mjs)，在本目录执行 `npm run figures` 更新。博客引用其中九张。品牌标志和首页交互组件单独维护。以下名称对应 `docs/figure/` 和 `docs/figure/reme5/` 中的文件。

| 图 | 要回答的问题 | 位置 |
| --- | --- | --- |
| reme-overview-animated | 系统有哪些部件 | 项目介绍与架构页 |
| reme-filesystem-flow-animated | Shell 与 Python 是否共享同一批文件 | 文件系统 |
| cover、layers | 怎样查询概览，哪些能力可选 | 介绍、设计长文 |
| files、index | 沙箱如何访问文件，四类索引各查什么 | Python 与索引检索入口 |
| full_text、tags | 证据怎样排名，标签怎样取交集或并集 | 全文索引、标签索引 |
| links、context | 反查引用时方向怎样变化，会话和概览如何关联 | 链接图索引、上下文索引 |
| pipeline、scopes | 什么时候写入，哪些信息值得跨项目保留 | 采集与记忆范围 |
| hub、reminders | 不同客户端怎样读，谁来发通知 | 接入与提醒 |
| plugins | 扩展输入还是扩展判断 | 插件入口 |
| request | 命令可见性与文件权限分别在哪一层判断 | 服务与权限 |
| shell | 如何检查语法树并让管道提前结束 | Linux-style Shell |
| storage | 读文件和写快照各需要哪些保证 | 接入存储后端 |

技术图沿用 overview 的透明画布、圆角细线、深浅自适应、青色文件操作、蓝色上下文与琥珀色提醒。箭头代表实际数据方向。静止帧必须包含全部语义。系统要求减少动态效果时停用动画。正文用本地化说明补足英文标注。

**动效规则**。连线通过短暂高亮提示传递方向，最多播放两次。箭头给出方向，静态标签标明来源和目标。正文和放大器使用站点选择的配色。项目介绍的原生 HTML 图片只为技术图添加放大按钮。

<a id="delivery"></a>

## 6. 实施顺序与验收

| 阶段 | 工作 | 通过条件 |
| --- | --- | --- |
| 1 · 设计 | 确定定位、读者路径、首屏和图示分工 | 两条路径的输入、输出和启用条件各自明确 |
| 2 · 文档 | 补齐中英架构与排障，梳理核心指南和示例 | 同样的命令得到同样的文件结果，模型整理的示例清楚标明前提 |
| 3 · 站点 | 首页、导航、演示数据、技术图与放大交互 | 首页能直接走到对应正文，示例来源可追溯，手机可读 |
| 4 · 验证 | 真实 CLI、构建、浏览器和仓库回归 | 下列检查有实际结果，区分已验证、待验证和阻塞项 |

### 检查清单

- 内容源为 docs/en、docs/zh 和仓库中已有 README。主题在 docs/.vitepress。Job 与 Skill 继续由 github-pages/scripts/generate-content.mjs 生成，不维护第二套手写参数表。设计记录留在 github-pages/，不进入公开导航。
- 保持 CNAME、默认语言入口、source map、站内搜索、sitemap 和 llms.txt。以生成后的 HTML 检查两种语言的导航、首页入口、图资源和站内链接。保留部署工作流，开发时只预览本地构建。
- 在隔离工作区跑真实文件服务示例，核对项目路径、命令输出和查询。对照配置核对默认权限、Agent 名称及模型要求。禁止将真实会话作为演示数据。
- 按顺序运行 npm test、npm run build。浏览器检查桌面和手机、明暗主题、语言切换、键盘、动效偏好及正文图示。再跑仓库测试和 pre-commit。
- 桌面 1440px、平板 768px、手机 390px 与窄屏 320px 均检查溢出、标题断行和按钮可用性。两种语言分别切换全部演示状态，检查站内搜索、图示放大、Esc 返回与禁用动画。
- 关键反例包括手写笔记只进入文件检索、新会话已有活动但概览未就绪、项目映射缺失、证据不可读、重复提醒与个人助手尚未送达。文档需要给出每种情况的判断依据。
