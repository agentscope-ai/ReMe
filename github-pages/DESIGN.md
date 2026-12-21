# ReMe 5 · 产品首页与文档设计

**修订计划 · 以当前工作区配置与实现为准**　[产品定位](#philosophy) · [读者路径](#journey) · [文档地图](#docs) · [首页分镜](#home) · [配图](#figures) · [实施与验收](#delivery)

ReMe 如何让 Agent 使用同一批文件，并在新的会话中查到有依据的上下文？

### 修订顺序

1. **核对实现。** 从两个预设出发，追踪授权文件操作、会话采集、收件箱引用、概览身份、索引查询及提醒。只把代码和公开契约中存在的对象画成系统组件。
2. **分开两条路径。** 文件示例用明确创建的 `project/mailer/mon.md` 与 `project/mailer/tue.md`。上下文示例使用配置后的项目、会话与全局概览。两条路径可以独立学习。
3. **统一首页与文档。** 修改中英文 README、快速开始、工具指南、博客、站点组件和生成脚本。项目按名称分目录。普通 Markdown 文件名由用户选择，路径示例不能被误解为系统特殊文件。
4. **按真实数据流改图。** 讲文件时只展示示例中存在的笔记，讲查询时展示 `list_context` 与 `origin_path` 的关系。移除把两个客户端串成固定流程的图。
5. **验收。** 在新工作区跑命令，对照输出、路径和磁盘状态。验证未配置项目、只有会话活动、已有概览三种情况。扫描生成站点与源文件，检查 SVG 和双语页面。

<a id="philosophy"></a>

## 1. 设计哲学和证据

**A local-first memory file system and a unified context layer for AI agents.** 中文统一为「面向 AI Agent 的本地优先记忆文件系统与统一上下文层」。

| 用户可以依靠什么 | 实现依据 | 表达边界 |
| --- | --- | --- |
| 人和 Agent 都能检查原文 | `reme/builtin/config/file_system.yaml`、`reme/components/index/` | Markdown 正文、frontmatter 与链接保存在文件里。关键词、标签和链接索引可以重建。不要把工作区当作可删除的缓存。 |
| 工具沿用熟悉的操作方式 | `reme/steps/file_system/_base.py`、`reme/components/file_system/`、`rust/src/` | Shell 支持一部分命令，每次调用独立。Python 通过沙箱里的 reme 对象读写。路径授权、后端读写与内容处理各有边界。 |
| 上下文有来源和适用范围 | `reme/builtin/config/default.yaml`、`components/connector/harness/journal.py`、`components/context_agent/overviews.py`、`components/index/context/local.py`（后三项位于 reme/ 下） | 自动整理需要配置模型与授权输入。会话、项目和全局是并列范围。普通笔记走 search，已整理的概览走 list_context，按 origin_path 读原文。 |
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
               list_context ← 上下文索引 ← OVERVIEW.md ← Context Agent
                                                     ↘ 有权限时可写提醒
```

| 想解决的问题 | 优先使用 | 读者要看到的边界 |
| --- | --- | --- |
| 已知路径，找一条原话 | `shell` 的 `cat` 或 `grep -n` | 行号随文件内容变化，复核时注意版本 |
| 对多份文件去重、汇总并写回 | `python` 和预置的 `reme` 对象 | 限定在沙箱和授权路径中。介绍结果大小和覆盖保护 |
| 记得主题，忘了文件名 | `search`、`list_tags`、`traverse` | BM25 排名、标签和链接图对应三种检索方式。索引刷新有延迟 |
| 想知道项目决定、最近会话或长期偏好 | `list_context` | 有概览时按 `origin_path` 继续读。会话先出现而概览还没生成时，路径可能为空 |
| 某项变化需要人介入 | `manage_reminder` | 去重、撤回、接收方已读属于收件箱。聊天或系统通知由个人助手负责 |

实现入口见 [文件预设](../reme/builtin/config/file_system.yaml)、[默认预设](../reme/builtin/config/default.yaml)、[文件系统](../reme/components/file_system/)、[会话记录](../reme/components/connector/harness/journal.py) 和 [上下文索引](../reme/components/index/context/local.py)。

<a id="journey"></a>

## 2. 两条可以分别验证的路径

### 手动读写项目笔记

`config=file_system` → 在 `project/mailer/` 创建两份示例笔记 → Shell 定位三行待办 → Python 统计两个不同的任务 → 读回周二笔记的第一行。统计过程只输出结果。示例无需模型，也无需绑定工作目录。

### 自动整理上下文

`default` → 授权日志目录并配置模型 → 新的已完成轮次 → `resource/<harness>/<session_id>.jsonl` 和各 Inbox 的范围引用 → Context Agent 按任务维护概览 → `list_context` 查询。项目目录映射由 `auto-project.projects` 配置，选取最深的匹配祖先。单独创建同名笔记目录不会设置项目映射。

| 默认位置 | 由谁维护 | 可检查的依据 |
| --- | --- | --- |
| `auto_memory/<harness>/<session_id>/OVERVIEW.md` | `auto_memory` | 会话标识、资源路径、工作目录、按 generation 记录的来源行范围 |
| `project/<项目名>/OVERVIEW.md` | `auto-project` | 项目名称与来源工作目录的映射 |
| `global/OVERVIEW.md` | `auto-dream` | 全局主题与长期有效的依据 |

[运行时](../reme/components/context_agent/base.py)在模型执行前[准备概览及身份字段](../reme/components/context_agent/overviews.py)。模型根据任务和证据整理正文与描述。返回 `completed` 且批次有效后才确认本批引用。概览存在与内容已整理是两种状态。查询到会话但 `origin_path` 为空时，不能假定已有可读摘要。

### 一件事在三种范围内的含义

| 范围与默认任务 | 同一示例中值得写下的内容 | 触发与读取 |
| --- | --- | --- |
| 会话 `auto_memory` | 邮件 42 在超时前已被接收，下一步复用消息 ID 验证 | 按来源与会话分组。用 `list_context type=session` 找进展 |
| 项目 `auto-project` | 团队决定验证服务端去重后再扩大重试次数 | 依据工作目录和项目映射。用 `list_projects` 检查归属，再查项目 |
| 全局 `auto-dream` | 多个项目都要求报告附上原始证据 | 定期判断是否有足够的跨项目依据。单次故障不足以建立长期偏好 |

三个任务各自处理引用。图中画并列分支，避免误导读者以为每条会话都会升级为全局规则。示例结论只用于说明范围，模型实际输出会变化。

<a id="docs"></a>

## 3. 文档地图

| 阅读任务 | 入口和后续页面 | 读完可验证的结果 |
| --- | --- | --- |
| 开始使用 | introduction → quick_start → integration → configuration | 能从项目笔记核实原文，理解模型边界，能选择接入方式 |
| 理解设计 | architecture，串起工作区、服务和两条记忆路径 | 能从工具调用追到文件，再从概览追到证据 |
| ReMe File System | file_system → shell → python → memory_search | 能区分原文匹配、排名检索、标签和链接，处理版本冲突 |
| Unified Context Layer | connector → context_agent → memory → context → reminder | 能判断会话有没有被采集、项目是否命中、提醒谁来送达 |
| 开发扩展 | plugins/ → harness_connector、domain_context_agent、auto-finance → contributing | 知道何时接入新日志，何时增加领域判断 |
| 运行与排障 | deployment、troubleshooting、reference/jobs | 有可执行的诊断步骤和准确的参数入口 |
| 深入阅读 | blog/、overview、GitHub | 长文、仓库介绍和代码各自有清晰入口 |

### 顶栏与侧栏

顶栏包括首页、入门、核心能力、集成、参考、提示词、博客。入门、核心能力、集成、参考和提示词共用站点的分组侧栏。提示词页内可双向跳转，使用顶栏语言图标切换时保留所选条目和段落。

| 栏目 | 侧栏分组 | 页面顺序 |
| --- | --- | --- |
| 入门 | 开始使用 | 认识 ReMe、快速开始 |
| | 原理与配置 | 设计与架构、配置与授权 |
| | 开源项目 | 项目介绍、开源贡献 |
| 核心能力 | ReMe 文件系统 | 工作区与存储、Shell、Python CodeAct、索引与检索 |
| | 统一上下文层 | 跨会话上下文、会话采集、Context Agent、记忆范围、主动提醒 |
| 集成 | 接入 Agent | Skill、CLI 与 MCP |
| | 插件开发 | 开发指南、接入新 Harness、领域 Context Agent |
| | 示例插件 | Auto Finance |
| 参考 | 接口 | Job API |
| | 服务运维 | 部署与恢复、问题排查 |
| 提示词 | Context Agent、Skill、Tool | 从各语言的配置和技能目录生成条目 |

Tool 按用途分组，默认展开文件操作。各组独立折叠，跳转时自动展开当前工具所在组。同组图标使用同一颜色，图形表示具体操作。

工具页的「原始模板」或「说明」展示一次工具描述。「参数」从 Job 的参数定义生成表格，在窄屏上按字段分组。有条件必填项时可以按操作查看，嵌套字段按需展开。复制 JSON 会复制完整的 Job 参数定义。

文档和提示词页共用自适应页边距。VitePress 负责收起侧栏和页内目录，正文按剩余空间伸缩。含图示、表格或代码块的文档可用更宽的版面，纯文字页限制行长。手机上将复制按钮收进标题行，长代码和宽表格只在自身区域内横向滚动。

每篇指南保留一个正式路径，中英共享一份分组定义。站点统计是独立仪表盘。点击顶栏的语言图标可直接切换当前页面的中英文版本。桌面和手机共用同一个入口。教程交代前提、输入、可观察结果和下一步，诊断页用「现象 → 检查 → 处理」。两种语言中的示例和路径必须一致。

### 内容如何维护

| 内容 | 唯一维护位置 | 站点使用方式 |
| --- | --- | --- |
| 教程、概念、排障、博客 | [中文](../docs/zh/) 与 [英文](../docs/en/) 中相同的相对路径 | 作为正文和搜索内容。快速开始的三组命令与输出同时供首页演示使用 |
| Job 参数与内置 Skill | [配置](../reme/builtin/config/) 与 [Skills](../reme/builtin/skills/) | 构建时生成参考页，手写指南只解释选用方法、限制和结果 |
| 插件与仓库说明 | 各自的 README 或对应语言指南 | 构建时映射进站点，编辑入口指向原文件 |
| 布局与导航 | [VitePress](../docs/.vitepress/) | 首页使用全宽布局。文档沿用侧栏、页内目录、全文搜索与原文链接 |
| 站点产物 | [生成脚本](scripts/generate-content.mjs) → `.generated/site` → `dist` | 两个目录随时可以重建，避免直接编辑 |

**正文结构**。教程从要完成的事开始，依次交代前提、命令、标明的输出、如何验证和失败时去哪看。概念页先用一个具体问题引出图，再解释权衡和实现边界。运行参考保留精确标识符。示例共用 `mailer`、`mail-42` 和同一组文件名。中文解释和英文界面标签保持对应。

**页面分工**。`introduction` 帮用户选择路径，`architecture` 讲组件关系与数据归属，`quick_start` 只演示文件操作。采集页讲日志与游标，Agent 页讲任务和确认，记忆页讲范围，查询页讲如何筛选和核实，提醒页讲谁应采取行动。博客保留完整故事，参考页便于按名称查阅。

<a id="home"></a>

## 4. 首页分镜与视觉

桌面首屏左侧呈现 ReMe 5、中文标题「换个 Agent，接着做。」或英文标题「Switch agents. Keep your context.」、产品定位、快速开始与架构入口。下方展示 GitHub Stars 与 Forks，链接到仓库对应页面。优先使用 GitHub 的公开统计，离线时使用截图提供的快照。

首页右侧是可点击的能力图。展开的书页代表能直接阅读的记忆文件，上方是 ReMe 标志。左边从 Markdown、Shell 与 Python、记忆检索进入文件操作指南，右边从会话采集、共享上下文、主动提醒进入上下文指南。六个入口同时可见，连线表示能力归属，不代表固定执行顺序。轻量动效可以暂停，跟随系统的减少动态效果设置。

| 滚动顺序 | 画面和文案 | 可操作的结果 |
| --- | --- | --- |
| ① 产品承诺 | 大面积留白，标题后半段渐变，右侧用展开的书页串起六个能力入口 | 快速开始直达可运行示例，了解工作原理进入架构页 |
| ② 从项目笔记找到依据 | 浅灰背景，一侧是「查找、去重、核实」，另一侧是深色终端 | 切换时同步改变命令、输出与指南链接。三个状态分别显示三行命中、数字 2、周二笔记原文 |
| ③ 记住什么，取决于下一步 | 一侧解释模型和授权，另一侧是一页可切换的记忆样本 | 选择会话、项目、全局，问题、回答、Agent 名、文件路径和文档入口同时更新 |
| ④ 把 ReMe 接入你的工作流 | 三个线性图标配短文案 | 接入 Agent、处理重要提醒、开发领域插件各通往一篇可执行指南 |

### 排版和交互规则

- 桌面内容宽度上限约 1140px。品牌图可铺满视口，正文回到适合连续阅读的行宽。主标题随屏宽变化，正文段落、按钮、命令行保持清晰的字号层次。
- 浅色以白和雾灰分段，深色以近黑和深灰分段。青蓝渐变只强调标题关键词与品牌，代码保留等宽字体。避免让所有段落都带背景框。
- 手机先读标题与操作，再看示例。保留六个触控入口，标题不截断。代码块内部横向滚动，正文与按钮始终在屏幕内。
- 演示由用户主动切换，切换后焦点留在原按钮，选中态可由读屏软件识别。关闭图片预览后焦点回到原处。无脚本时仍可通过普通链接进入教程。
- 首页不请求本地服务、不读取真实会话、不加载远端视频。首页演示使用构建时校验的样例，帮助首次访问者安全理解产品。

<a id="figures"></a>

## 5. SVG 图示清单

视觉基准为 [透明动画总览](../docs/figure/reme-overview-animated.svg)。保留两张已有动画，统一九张专题图，首页用双语组件展示可交互的能力图。以下名称对应 `docs/figure/` 和 `docs/figure/reme5/` 中的文件。

| 图 | 要回答的问题 | 位置 |
| --- | --- | --- |
| reme-overview-animated | 系统有哪些部件 | 原理页，保留原稿 |
| reme-filesystem-flow-animated | Shell 与 Python 是否共享同一批文件 | 文件系统 |
| cover、layers | 怎样查询概览，哪些能力可选 | 介绍、设计长文 |
| files、index | 请求在哪里受到限制，如何回到原文 | 工具与检索 |
| pipeline、scopes | 什么时候写入，哪些信息值得跨项目保留 | 采集与记忆范围 |
| hub、reminders | 不同客户端怎样读，谁来发通知 | 接入与提醒 |
| plugins | 扩展输入还是扩展判断 | 插件入口 |

技术图沿用 overview 的透明画布、圆角细线、深浅自适应、青色文件操作、蓝色上下文与琥珀色提醒。箭头代表实际数据方向。静止帧必须包含全部语义。系统要求减少动态效果时停用动画。正文用本地化说明补足英文标注。

**动效规则**。只有表示读写、采集或传递的连线才需要流动。箭头给出方向，静态标签标明来源和目标。路径高亮按读取、处理、写回的顺序播放。三种记忆范围可以同时亮起。提醒动效停在接收方收件箱，送达由独立步骤表示。品牌图只作装饰，避免抢占正文阅读注意力。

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
