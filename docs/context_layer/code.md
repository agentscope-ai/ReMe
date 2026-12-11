# Code：沿用现有框架，重构 Context Agent

主要改动范围固定为 `reme/components/proactive/` 与 `reme/steps/proactive/`，配置统一修改 `reme/config/proactive.yaml`。Schema、枚举、导入注册和客户端按接口变化配套更新。

Component 负责长期能力和生命周期；Step 负责一次调用的 workflow。Context Agent 是运行角色的新名称，不要求改动这两个包名或配置入口名。

## 1. 当前实现与主要差异

以下路径均已对照当前工作区代码；右栏是待实施的变化。

| 当前实现 | 现状 | 目标变化 |
| --- | --- | --- |
| `reme/components/proactive/runtime/proactive.py` | ProactiveAgentRuntime，负责选批、配置、调度、提交与恢复 | 改为 ContextAgentRuntime，保留同一运行框架 |
| `reme/steps/proactive/agent.py` 与 `agent.yaml` | query 直接嵌入任务正文、事件信息及附件路径 | query 只放本轮身份、操作说明和可信范围；材料与任务分别通过两个读取工具取得 |
| `runtime/skills/proactive_record.yaml` | 记录正文、历史检索与提醒字段耦合 | 拆成 record_memory.yaml 与 hands_up.yaml |
| `runtime/skills/memory_dream.yaml` | 主题整理与 submit_summary 提醒耦合 | 改为 consolidate_memory.yaml，提醒复用 hands-up |
| `runtime/skills/plan_next_wakeup.yaml` | 调用 control_proactive_runtime，按分钟调整 | 改为 manage_next_wakeup.yaml，sleep_time 明确使用秒 |
| `reme/schema/auto_project.py` | MemoryTarget、来源路径归一化、最长目录匹配 | 复用路径匹配，补充 research、task 目标及精确检索目录 |
| `reme/steps/index/search.py` | project 限在项目目录；其他记忆类型默认可搜整个 digest | 收紧为本轮 history_directory，含召回、结果和链接展开 |
| `reme/steps/proactive/tools/list_memory.py` | 读取绑定目录；识别 PROJECT.md 为普通 Markdown | 改识别 OVERVIEW.md，覆盖项目、研究和专项任务 |
| `tools/check_markdown.py`、MarkdownRun 与自动工具绑定 | Agent 调用检查；提交时再次检查提醒字段、主题元数据及链接 | 移除独立工具和旧提醒格式检查，保留必要的内部元数据解析与文件约束 |
| `tools/manage_notebook.py` 与 `_notebook_store.py` | Todo、Idea 共用入口；Todo 活跃 JSON 与归档 JSONL 分开 | 收敛为 manage_todo.py 与 TodoStore，移除 Idea 分支，Todo 改为每项目 todo.jsonl |
| `reme/components/proactive/inbox/`、`outbox/` | 持久化输入、消费凭据、投递重试与恢复 | 复用；提醒改为引用独立 Reminder Store 的消息 |
| `reme/steps/proactive/connector/` | Codex、Claude Code、截图、财联社与行情采集 | 保留采集实现，调整接收 Agent 和管理协议 |
| `reme/config/proactive.yaml` 与现有 Wrapper 变体 | 预设、服务 Job、Wrapper 与工具绑定 | 保留配置入口，原地调整 Component、Job、技能和工具绑定 |

当前 `max_local_search_calls` 超限只记录警告后继续，不能当作严格限制。原生 `rg` 的目录与最多 3 次由技能约束；ReMe 搜索工具的目录在代码中强制，分别验收。

## 2. 目标代码位置

本轮保留 `proactive/` 作为现有内部包位置，避免为了讲述方式改动共享 Chat、Inbox、Outbox 的所有路径。对外名称、运行类和 backend 改为 Context Agent；共享的 component_type 仍是 agent_runtime。

```text
reme/components/proactive/
├── runtime/
│   ├── base.py                      # 共享生命周期与会话
│   ├── chat.py                      # Chat Agent
│   ├── context.py                   # 原 proactive.py
│   ├── context.yaml                 # Context Agent 提示模板
│   └── skills/
│       ├── record_memory.yaml
│       ├── consolidate_memory.yaml
│       ├── hands_up.yaml
│       ├── manage_todo.yaml
│       ├── manage_next_wakeup.yaml
│       ├── manage_context_agent.yaml
│       └── manage_connector.yaml
├── reminder/
│   └── local.py                     # ReminderStore：消息与状态源文件
├── inbox/                           # 沿用输入和消费凭据
├── outbox/                          # 沿用异步投递与重试
├── manager/                         # Agent 发现、配置与动态 Runtime 生命周期
└── connector/                       # SSE 与采集管理

reme/steps/proactive/
├── context_agent.py                 # 原 agent.py 的本轮处理流程
├── scheduler.py                     # Background Job 内的调度 workflow
├── agent_api.py                     # 服务请求、会话查询与订阅 workflow
├── overview.py                      # 请求范围内的状态查询和展示
├── chat/                            # 对话、通知筛选和提醒展示 workflow
├── connector/                       # 一次采集、转换、保存与投递 workflow
└── tools/
    ├── read_inbox_once.py
    ├── read_task.py
    ├── read_recent_memory.py
    ├── manage_reminder.py
    ├── submit_notice.py               # 原 submit_chat_reply.py，仅通知临时分支可用
    ├── manage_todo.py
    ├── _todo_store.py
    ├── manage_next_wakeup.py
    ├── manage_context_agent.py
    └── manage_connector.py

reme/schema/
├── context_agent.py                 # 配置、管理请求与目标模型
├── context_round.py                 # 类型化的本轮状态
├── reminder.py                      # 消息与已读状态
└── todo.py                          # Todo、进展及各动作请求
```

技能源继续使用当前 YAML 模板机制，动态渲染为实际 Agent 可读的技能文件。新增主题或项目时只渲染本轮目录，不复制另一套技能实现。

## 3. 责任放在哪一层

### 3.1 判断标准

先问“这项能力由谁启动、谁停止、哪些状态需要跨调用保留”，再问“一次请求要按什么顺序完成哪些操作”。

| 层 | 要做的事情 |
| --- | --- |
| Component | 持有长期依赖、共享状态、锁、会话、队列和需要关闭的资源，提供可靠操作 |
| Step | 使用当前 RuntimeContext 校验输入、组织执行顺序、调用组件或模型、写入本次 Response |
| Job | 组合 Step，提供 schema 与调用入口；Background/Cron Job 负责长循环的监督、停止与重试 |
| Service | 沿用 CLI、HTTP、MCP 的校验和传输约定 |
| Skill | 指导提炼、去重、推理、简洁表达和提醒判断 |

“长期”不等于每个类都注册成 Component。辅助类可以由已有组件统一持有和关闭；单次流程中的临时文件、线程和 Task 可以归本次 Step，但必须在本次调用结束前清理或等待完成。

组件使用非 BASE 的 component_type 和 backend 注册，Step 注册对应的 *_step，通过 components/steps 的包导入完成发现。Step 通过 Ref 获取已启动的依赖，不在 execute 中临时创建另一份 Manager 或共享客户端；配置引用的依赖归 Application，组件自己创建或通过 standalone default_factory 创建的子资源由创建者负责关闭。

### 3.2 放在 components/proactive 的能力

| 组件与位置 | 启动与关闭负责什么 | 跨调用持有的状态 | 暴露的可靠操作 |
| --- | --- | --- | --- |
| BaseAgentRuntime，`runtime/base.py` | 启动和关闭自建 Inbox/Outbox，释放会话和技能租约，取消并等待活动执行 | execution_lock、活动 Task 集合、会话引用、实时运行视图 | 执行租约、会话获取、活动注册、停止工作 |
| ContextAgentRuntime，`runtime/context.py` | 读取定义、恢复固定批次与待投递引用；关闭时沿用 Runtime 收尾 | 本轮 ContextRound、事件批次、重试状态、调度状态、待提交意图 | claim/release 本轮、暂存提醒和下次时间、可靠提交与恢复 |
| ChatAgentRuntime，`runtime/chat.py` | 启动聊天通知资源，关闭前台与通知执行，释放原生会话 | 当前 Chat 会话、前后台协调锁、通知批次、前台请求恢复状态 | chat_turn、notification_turn、回复提交、投递恢复 |
| LocalAgentManager，`manager/local.py` | 发现 Agent；创建并关闭自己拥有的动态 Runtime；静态 Runtime 由 Application 持有 | Agent 注册表、动态实例、管理锁、共享状态视图 | create/update/delete/resolve、事件路由、状态查询 |
| EventInbox / NotificationInbox，`inbox/` | 获得队列租约，恢复凭据，关闭队列资源 | 待处理项、claim、消费历史、容量计数与条件变量 | append、snapshot、claim、ack/nack、保留引用 |
| NotificationOutbox / ChatOutbox，`outbox/` | 恢复未完成投递；关闭并释放所属资源 | 投递意图、pending 集合、错误状态 | prepare、deliver、读取和恢复；每次调用由 workflow 决定何时执行 |
| ConnectorManager，`connector/manager.py` | 创建并关闭共享 HTTP 客户端，启动、暂停、取消并等待 SSE 接收任务 | 来源配置、连接 Task、重连游标、接收及待投递状态、采集统计缓存 | 来源管理、启停连接、保存标准事件、可靠入队和恢复 |
| ReminderStore，`reminder/local.py` | 初始化工作区共享存储与可重建索引；关闭时停止新写入并释放缓存等资源 | 跨 Agent 提醒索引、短 ID 命名空间、消息与状态访问锁 | read、add、mark_read、幂等发布；不决定是否通知 |

AgentWrapper 是现有外部依赖组件，继续管理 SDK、客户端和原生会话能力；本次不在 proactive 下复制一套 Wrapper。Runtime 使用它，Step 调用模型时也通过该依赖。

ReminderStore 作为独立组件，是因为它需要跨 Agent 共享索引、ID 与并发约束。注册对应组件类型和 backend，并通过应用依赖绑定；一次消息处理仍由 ManageReminderStep 组织。

SSE 的常驻接收、协议解析、游标和断线恢复属于 Connector 的长连接能力，可以留在组件内部。根据消息研究什么、写什么记忆、是否提醒等领域判断放在 Step/Skill，组件启动时不自行运行模型分析。

### 3.3 放在 steps/proactive 的 workflow

| Workflow / Step | 一次调用做什么 | 依赖组件及归属 |
| --- | --- | --- |
| ContextAgentStep，`context_agent.py` | 获取执行租约，选择并准备材料和任务快照，绑定技能与工具，调用模型，组织结果提交，异常时释放本轮 | Context Runtime 持有本轮和锁；Step 持有本次输入、模型输出与临时处理状态 |
| AgentManagerLoopStep，`scheduler.py` | 一次 tick 检查时间、待办事件和重试状态，按条件调用 run_context_agent Job；后台调用中循环 tick | Manager 提供实例；Runtime 保存调度与 worker 状态；Background Job 管循环生存期 |
| ChatAgentStep，`chat/agent.py` | 一轮前台对话，准备 query 和调用参数，执行并转发模型流 | Chat Runtime 提供会话与执行保护，Wrapper 提供模型调用 |
| ProcessChatNotificationsStep，`chat/notifications.py` | 处理已选通知批次，决定发送或静默，提交结果 | Chat Runtime 和 Inbox/Outbox 提供批次与可靠提交 |
| ChatNotificationsLoopStep，同上 | 一次 tick 按优先级、空闲时间和窗口选择批次，调用 process_chat_notifications Job | Chat Runtime 保留通知 worker、退避状态；Background Job 监督循环 |
| Connector Steps，`connector/` | 完成本次截图、Codex/Claude Code 增量扫描、财联社采集，转换并保存材料，投递标准事件 | 复用当前文件与客户端能力；持久检查点写文件，任务结束不遗留自建常驻客户端 |
| 管理工具 Steps，`tools/` | 校验管理请求与权限，调用 Manager、Runtime 或 Store，返回本次操作结果 | manage_context_agent 不亲自持有动态 Agent；manage_connector 不亲自维护 SSE Task |
| 本轮读取及控制 Steps，同上 | 读取准备好的固定批次与 TASK，检索记忆，或暂存提醒、下一次执行决定 | 从 Runtime 获取可信 ContextRound；不另选一批事件，不自行 sleep 或启动定时器 |
| Todo Step，`tools/manage_todo.py` | 校验 action 与权限，完成一次 Todo 查询、修改或进展更新 | 使用 TodoStore 文件事务辅助类；单次操作结束释放锁和文件句柄 |
| API / Overview Steps，`agent_api.py`、`overview.py` | 查询、追问、取消、读取会话，或维持本次请求的流式订阅 | 共享视图和执行状态在组件；订阅 Task 随请求结束清理 |

Step 字段与 self.kwargs 只属于当前调用。业务数据经 context.data 传递，结果写 Response；不能用上一次 Step 实例中的字段保存下一次执行的游标、连接或任务列表。

### 3.4 辅助类不额外注册

| 辅助对象 | 由谁持有 | 为什么不单独成为 Component 或 Step |
| --- | --- | --- |
| RuntimeSessions、RuntimeSkills、LiveTurns、ForegroundRequests | 所属 Runtime | 是该 Runtime 的内部能力与状态，资源由 Runtime 统一收尾，没有独立配置和共享生命周期 |
| RuntimeRegistry | AgentManager | 负责定义文件解析与更新；Manager 负责实例创建和关闭 |
| ConnectorControls、CollectorFacts、SSEFrame 与解析器 | ConnectorManager 或调用它的采集流程 | 控制文件、缓存和协议辅助能力；不用每个缓存或解析器注册一层组件 |
| TodoStore | 本次 Todo 操作 | 复用文件事务、路径校验和短期租约，不持有常驻连接或后台任务 |
| ContextRound、事件和请求模型 | Runtime 或本次请求 | 是有类型的数据，放 schema；没有独立执行行为和生命周期 |

ContextRound 由 Runtime 创建并持有，工具从当前 RuntimeContext 获取可信引用。不要把可变本轮状态塞进无类型全局字典，也不要接受客户端提交的内部上下文。

### 3.5 循环与异步任务的责任

当前 scheduler.py 与 chat/notifications.py 已由 Background Job 执行。保留这条路径，不在 Manager.start() 再启动第二套调度循环，也不为每个预设创建独立调度器。

- Background Job 启动监督任务、提供 stop_event，停止时唤醒、取消并等待循环退出。
- Loop Step 组织 tick 与 workflow 调用；它创建的 worker 必须登记到对应 Runtime，循环退出时取消并等待本循环启动的 worker。
- Runtime 提供全局 stop_work，供删除、暂停或应用关闭使用；关闭时再次取消并等待自己仍持有的活动执行，作为幂等收尾。
- ConnectorManager 自己启动的 SSE 常驻任务由它的 close 取消并等待，共享 HTTP 客户端也由它关闭。
- Step 中的临时线程或流式订阅，必须在 finally 中等待或清理；跨请求继续运行的执行须交给 Runtime 的活动登记，不能靠请求结束后悬空的 Task 存活。

因此不能仅凭“有 while 或 create_task”决定代码必须搬到 Component。判断依据是这项任务的生存期、状态归属和取消责任是否明确。

### 3.6 启停与调用关系

```text
Application
├── 按依赖启动 Components
│   ├── AgentWrapper / ReminderStore
│   ├── Chat Runtime / 静态 Context Runtimes
│   │   └── 各自创建并拥有 Inbox、Outbox 和会话辅助对象
│   ├── AgentManager
│   │   └── 发现、创建并拥有动态 Context Runtimes
│   └── ConnectorManager
│       └── HTTP 客户端与 SSE 接收任务
└── 组件就绪后启动 Jobs
    ├── agent_manager_loop → Loop Step → run_context_agent → ContextAgentStep
    ├── chat_notifications_loop → Loop Step → process_chat_notifications
    └── 采集 Cron Jobs → Connector Steps → EventInbox
```

关闭时先停止 Jobs 及其活动 workflow，再按依赖逆序关闭组件。静态 Runtime 归 Application；动态 Runtime 归创建它的 AgentManager；Runtime 负责自己创建的 Inbox/Outbox。借用的 Wrapper、ReminderStore 等应用组件不由每个 Runtime 重复关闭。

组件启动失败时回收已创建资源；组件启动只准备与恢复能力，不通过调用模型来完成业务。运行中的暂停、删除、断线恢复与异常取消沿上述同一套归属处理。

## 4. 核心改动

### 输入准备与本轮读取

复用现有 Inbox claim/ack/nack 与冻结批次机制，补上展开后内容预算、附件准备、覆盖清单和逻辑 round_id。`read_inbox_once` 只返回当前轮准备结果，不自行 claim 新事件。

同一逻辑批次失败后重试时保留 round_id；新的模型执行有新的 attempt_id。事件选取、项目归属和研究主题归属在一轮中固定，不能因为处理中修改映射而写到另一个目录。

### 记忆与提醒解耦

删除新记录对 `reminder_priority`、`reminder_message` 的依赖。将原 submit_summary 的提交意图能力合入 manage_reminder，改用消息文件与状态文件作为提醒来源。

现有 `commit_round()` 把 interval 完成与 daily 记录中的提醒绑定。重构为检查本轮 Reminder 意图，允许“没有 daily 正文但有约定提醒”，也允许“主题整理成功但静默结束”。用户明确要求结束时通知的任务，仍须校验结束消息存在。

消费凭据包含本轮输出引用、待发布提醒及调度决定。Outbox 只负责将已提交提醒交给接收方；重启恢复不能依赖模型再生成同一句提醒。

### 主题记忆与检索

扩展现有 MemoryTarget，区分维护目录与历史搜索目录。Daily 的历史目录是 daily；Personal、Procedural、Wiki 各自收窄；项目和研究一轮仅绑定一个目标目录。

检索过滤在召回前生效，结果输出和链接展开继续复核。list_memory 识别 OVERVIEW.md 为普通 Markdown，其他主题保留 name/description 的内部解析校验；无效文件返回具体路径和字段，读取和提交复用同一套解析逻辑。

移除 CheckMarkdownStep、check_markdown Job、注册、自动工具绑定和技能中的必调步骤。原 MarkdownRun 中依赖提醒 frontmatter 的检查随记录与提醒解耦移除，不再把通用 Markdown 检查报告作为消费凭据或提醒提交的条件。保留 topic_metadata 等已有解析函数，以及工作区路径、原子写、并发版本和结构化请求校验。

正文事实、时间、含义和受影响的链接由技能要求回读核对。不要把“Markdown 格式通过”当作“事实正确”，也不因整个目录已有一条无关断链而阻塞本轮处理。

### Todo 与 JSONL

将现有 NotebookStore 中的工作区限制、项目名规范化、路径锁、原子写和跨项目移动恢复收敛到 TodoStore。Todo 改为一行一个完整对象；关闭不归档到另一份文件。进展使用服务器生成的短 ID，不再依赖“原时间加原正文”匹配。

移除 Idea 与 Notebook 的整条业务分支：

- 后端删除 Idea、IdeaRequest、kind 分发、source_idea、从想法创建待办、想法归档与恢复，以及 idea_count 统计。Todo 类型和请求统一到 todo.py，旧 notebook.py 中仍需使用的项目名校验一并迁入。
- 工具和配置统一为 manage_todo、ManageTodoStep、manage_todo_step、manage-todo 和 todo_permissions；删除旧注册、导出、技能、Job、Manager 允许项与重复入口，不保留同义别名。
- Store 仅管理 todo.jsonl，移除 ideas.json、ideas_archive.jsonl 的读取与写入分支。历史想法不自动转成 Todo。
- Studio 的 Desktop、Mobile、Web 工作台统一展示“待办 / Todo”，移除 Idea 页签、编辑表单、转待办按钮、关联选择、数量统计和类型定义。共享客户端从 notebook.ts 收敛为 todo.ts，界面与调用方同步更新。
- 更新旧 Notebook/Todo/Idea 测试，保留路径安全、事务恢复与进展测试，移除 Idea 专用用例；新增验证旧 kind、source_idea 参数被拒绝，而不是静默忽略。

操作权限在工具端检查。自动进展追加使用工具请求幂等键防止同一次请求重放；模型跨次重试生成了不同措辞时，仍需读取并合并已有进展，不能宣称自动解决所有语义重复。

## 5. 管理入口与调用方

`manage_context_agent` 接管生命周期、预设、项目路径映射与研究主题配置。现有 `manage_projects` 的能力并入其中，复用路径校验和并发版本检查，不再保留独立的同义管理入口。

`manage_connector` 负责采集来源与输出名单；send_inbox 接管手动事件投递。更改 output_dict 只影响后续路由，已准备、待投递的数据保持原接收者，remote_client 与接收名单独立。

| 当前入口 | 目标入口 |
| --- | --- |
| manage_proactive_runtime | manage_context_agent |
| manage_projects | 并入 manage_context_agent 的 projects 管理 |
| manage_notebook、manage-notebook | manage_todo、manage-todo；删除 Idea 分支与 Notebook 包装层 |
| control_proactive_runtime | manage_next_wakeup |
| submit_summary、daily 内的提醒字段 | manage_reminder(action=add) |
| list_task_reminders、read_agent_reminder 的后台提醒读取 | manage_reminder(action=read)，客户端显式 mark_read |
| list_agent_inbox 的 Context Agent 事件查看 | read_inbox；Remy 的内部通知队列仍由 Chat 处理 |
| manage_connector(action=send) | send_inbox |
| location_list | list_locations；同步 Job、Agent 绑定及客户端调用方 |
| submit_chat_reply | submit_notice；保留 send/skip 语义，仅通知临时分支可用 |
| check_markdown | 移除；必要格式约束由内部解析与对应工具校验承担 |

管理 Step 依赖通用 AgentManager 与 Store，去掉“必须存在 Remy 才能管理上下文”的绑定。Remy 只是默认演示接收者；没有 Chat 实例时仍可采集、整理、保存和读取提醒。

工具核对覆盖三处来源：proactive.yaml 中显式 job_tools、schema 中自动追加项、执行 Step 中动态绑定项。位置工具改名为 list_locations；通知分支改用 submit_notice，联网检索保留 dashscope_search；移除 check_markdown 自动追加；循环控制改为 manage_next_wakeup。完整目标清单与各 Agent 绑定见 [tool.md](./tool.md)，不能仅检查 tools/__init__.py 就判断是否齐全。

通知工具改名同步覆盖 submit_notice.py、SubmitNoticeStep、submit_notice_step、SubmitNoticeRequest、Job 注册，以及 chat/notifications.py 的动态 job_tools 和 notifications.yaml 的工具调用说明。原先的分支身份校验、批次提交与 send/skip 行为沿用，不增加第二套提交实现。

可选的 ReMe 联网检索复用 steps/common/dashscope_search.py；位置读取复用 steps/location/list.py，不在 proactive 下重复实现。注册 Job 与给 Agent 绑定工具是两步，缺少任何一步都不能声称该工具可用。

重命名必须覆盖注册、枚举、Pydantic schema、内置配置、技能、类型导出、CLI、HTTP/MCP 客户端、测试、文档，以及 Studio 工作台中的展示与表单。Chat Agent 的对话职责和流式终止协议保持不变。

当前 `reme/config/default.yaml` 已有旧的 auto_memory、auto_dream 提取 Job。本次在 `reme/config/proactive.yaml` 中定义的同名 Job 是预设管理门面，不在同一服务配置中注册两套输入协议。旧提取算法可以继续由内部 Step 使用；集成、插件、benchmark 和 cookbook 调用方须逐项检查，不能仅修改 Job 描述后声称完成。default 等其他配置不在本次直接替换范围内。

## 6. 实施顺序

1. **先固定边界与协议。** 以两个 proactive 目录为主要范围，按第 3 节明确 Component、workflow Step、Job 及辅助类归属，再定义 ContextRound、Reminder、Todo 及请求 schema。
2. **拆开输出。** 新增 ReminderStore，让 reminders 独立存储；调整提交和恢复，再拆 record-memory 与 hands-up。先完成“记录、提醒可分别存在”。
3. **收口输入。** 增加 read_inbox_once、read_task、read_recent_memory，替换 query 中重复嵌入的材料，验证完整读取和失败重试。
4. **收紧整理范围。** 更新 consolidate-memory、list_memory、search_workspace、OVERVIEW.md 与目录检查，移除独立 Markdown 检查工具及旧提交依赖。
5. **收敛 Todo。** 删除 Idea 与 Notebook 包装层，统一 manage_todo，调整 JSONL、进展 ID、动作及自动权限，同步 Studio 和客户端。
6. **接上管理与预设。** 在 reme/config/proactive.yaml 原地更新 Component、Job、manage_context_agent、manage_connector、CLI 门面与四类预设；沿用现有 Wrapper 变体，完成动态研究和专项任务示例。
7. **清理命名并集成验证。** 移除已被替代的运行类、技能和公共入口，更新正式中英文指南。此目录本身仅保存中文方案。

每步以一套最终协议实现，避免同时维护两套 Runtime。涉及旧文件布局的实际切换单独核对源数据，不在服务启动时自动删除记忆或覆盖任务要求。

## 7. 验收

| 场景 | 应验证的结果 |
| --- | --- |
| Claude Code / Codex 同一事件重投 | 只处理一次；保留新材料的真实差异，不仅按摘要文字去重 |
| 项目路径相似、嵌套或来自 Windows | 按原始 working_directory 和目录边界匹配；最深路径优先；未匹配不启动项目模型 |
| 输入在读取期间有新事件到达 | 本轮快照不变；新增事件进入下一轮 |
| 重复 read_inbox_once 或工具传输重试 | 不推进队列；逻辑重复调用不重复返回材料；同请求重试结果一致 |
| 附件缺失、图片不支持、全文超预算 | 明确失败或等待拆分，不静默截断，不确认消费 |
| Personal 搜索传入跨目录 filter 或链接 | BM25、embedding 与链接展开都不能越界 |
| 只有普通整理、没有新事实 | 不重复写记录，不发提醒；允许合法的无改动提交 |
| 到约定提醒时间，但业务没有新进展 | 按任务要求产生提醒，不强制创建空 daily |
| 最近 10 条中已提醒同一进展 | 默认不再提醒；新更正或新计划时间可独立判断 |
| 提交后进程退出、投递失败或客户端重复确认 | 提醒可恢复投递，不重跑模型；重复标记已读保持一致 |
| Todo ID 冲突、进展修改、关闭、重开、跨项目移动 | 冲突重试，进展原时间保留，状态与文件一致，失败不会丢条目 |
| Todo 独立入口与 Idea 清理 | 各端只展示待办；无 Idea 操作、统计、关联或 kind 分发；manage_todo 覆盖全部待办动作 |
| Markdown 检查收敛 | 工具列表无 check_markdown；普通记录可直接提交，主题元数据错误仍有明确诊断；正文不再携带提醒字段 |
| 一次性任务、允许继续、循环、Cron | 各自按定义完成或继续；失败不提前结束；秒与分钟换算正确 |
| Connector 为空接收者但有 remote_client | 仍按配置上传；不新投递到 Agent，pending 数据保留 |
| 新建 SSE、定时研究、项目跟进 | 分别核对配置保存、实际入队、模型处理和提醒展示 |
| 启动失败、关闭、删除动态任务、取消请求 | 每项 Task、客户端、队列租约都有明确 owner；停止后无悬空 worker，借用组件不重复关闭 |
| Component / Step 边界 | 组件启动不运行模型业务；Step 不跨调用保留连接或游标；循环仍由现有 Background/Cron Job 监督 |

聚焦现有 `test_agent_inbox.py`、`test_proactive_runtime.py`、`test_proactive_reliability.py`、`test_proactive_delivery_fixes.py`、`test_memory_dream.py`、`test_auto_project_memory.py`、`test_notebook.py`、`test_manage_connector.py`、`test_sse_connector.py` 及管理接口测试，再按改动扩展。

实现时执行聚焦 Python 测试、完整 unit 与 pre-commit；影响 Studio 时运行 format/typecheck/test；文档运行 github-pages 的 test 与 build。真实模型和跨设备验证使用隔离工作区，不拿用户记忆作测试数据。

## 8. 更低成本与及时响应的证据

使用相同的事件回放，比较重构前后模型启动次数、Token、工具调用、重复文件读取量、无价值记录与重复提醒数量。分别测量采集到入队、入队到开始处理、处理到提醒展示的延迟，并保留 P50/P95。

不能只报告 Token 下降：同时检查重要进展是否漏掉、整批材料是否读全、用户要求是否遵守。模型配置和价格不同会影响成本，先报告实际用量；要换算金额时再记录当时采用的价格。
