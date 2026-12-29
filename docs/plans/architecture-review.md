# ReMe 整体设计评审

2026-12-28 · 基于 `main` 的 `c325c8a1` 和当前工作区改动 · 设计决策与验证记录

**保留三层代码、两个内置插件和一条 Job 执行路径。优先理清持久数据和调用授权的归属，再整理目录。** 框架已经能独立运行，但在执行过程中，部分模块仍需要读取另一个模块的内部状态。换预设、共享模型进程或增加助手时，这些隐含约定最容易出问题。

本文补充[重构计划与验收记录](application-routes.md)，只讨论整体设计。按新项目处理，接口调整时同步替换调用方、配置、测试和中英文文档，不保留旧别名或迁移分支。同一版本切换预设、重启和取消仍要保护已保存的数据。

## 1. 先确定一条规则应该放在哪里

| 位置 | 它回答的问题 | 应当由它负责 |
| --- | --- | --- |
| [`app/src`](../../app/src/) | 换成另一个 Python 应用，这项能力还需要吗？ | 应用生命周期、注册、依赖图、Job、Step、Task、调度、服务、Agent 调用和 SDK 适配 |
| [`reme/core`](../../reme/core/) | ReMe 怎样使用框架？ | 应用组装、工作区约定、跨插件共用的业务契约、调用授权、协议结果呈现 |
| [`plugins/file_system`](../../reme/plugins/file_system/) | 这次允许读写什么？文件操作怎样保证正确？ | 存储、路径权限的最终执行、原子写入、文件工具、索引、查询已有摘要 |
| [`plugins/context`](../../reme/plugins/context/) | 哪些材料要处理？何时算处理完成？ | 采集、投递、资源保留、收件箱、证据核验、记忆整理、Skill 和提醒 |
| [`reme/builtin`](../../reme/builtin/) | 这次部署选择哪些能力？ | 预设、实例、明确的投递关系、调度组合和随包提供的 Skill 资源 |

这里有两种不同的视角。**代码有三层**，即框架、ReMe 的框架适配与业务插件。**产品有两层能力**，即文件系统与上下文。`builtin` 是交付的配置和资源，无需再增加一个运行层。

### 值得保留的设计

- CLI、HTTP、WebSocket 和 MCP 共用 `Job → Step → Component`。固定路由在[计划编译](../../app/src/config/routes.py)时检查，在[服务启动](../../app/src/services/routes.py)时挂载。应用处理收发，业务操作继续走 Job。
- 一个应用可以只用 `reme_app`，也可以只启用文件系统。静态检查中，`app` 没有导入 `core` 或业务插件，两个内置插件之间只有 `context → file_system` 的导入。[独立框架测试](../../tests/integration/test_codex_tool_scope.py)值得长期保留。
- 三个记忆助手共享批次执行流程，各自定义目标目录和任务。保留两个内置插件即可。独立发布、单独安装的 [Auto Finance](../../plugins/auto-finance/) 继续放在发行包外。
- 工作区文件保存事实。索引、图和缓存可以重建。判断任务能否确认、原文能否清理时，要查持久记录。

## 2. 最先解决的两个归属问题

### 2.1 已决定按保留期清理资源

旧实现根据当前预设加载的收件箱保护未读副本。在同一工作区采集同一个会话后，启动助手会保留过期原文，改成只采集却会删除它。两种结果都取决于启动了哪些助手。

**磁盘空间优先。** [清理任务](../../reme/plugins/context/components/resource_store/harness/cleanup.py)只检查受管副本的归属、版本和保留时间。待办不会延长保留期。完整部署、单助手和仅采集的配置遵守同一规则。清理无需启动或读写收件箱，也不会删除客户端日志和已生成的摘要。默认会话原文保留 90 天，附件图片保留 7 天，独立截图保留 3 天。到期后由下一次清理任务回收。

| 处理时的材料状态 | [收件箱](../../reme/plugins/context/components/inbox/harness.py)和 Context Agent 的行为 |
| --- | --- |
| 仅图片过期 | 继续处理原文，省略已失效的图片入口 |
| 原文过期或已被替换 | 移除失效引用，跳过该条，不记为已处理。其余有效材料照常处理 |
| 整批没有有效材料 | 返回 `skipped`，不生成摘要，不调用模型 |
| 暂时无法读取 | 保留待办，稍后重试 |
| 处理期间原文失效 | 不确认本批，已完成的文件改动保留。下一次取件时移除失效引用 |

正在采集或等待重放的会话保留必要的事务保护。清理后保留采集位置，防止重启时把历史对话再次投递。中断恢复、权限和切换预设的验证见[收件箱测试](../../tests/unit/test_harness_inbox.py)。

### 2.2 每个 Application 管理自己的组件

**同一应用内通过 `refs` 共享实例。** 每个 [Application](../../app/src/core/application.py) 创建自己的[组件图](../../app/src/core/component_graph.py)，按依赖顺序启动组件，关闭时顺序相反。即使两个应用复用同一份启动计划和工作区，也各自创建组件。

例如，两个 Codex Wrapper 的 `refs.app_server` 都指向 `default` 时，它们使用本应用的同一个 Codex App Server。服务实例随应用关闭，[会话归属记录](../../app/src/core/agent_sessions.py)则保存在磁盘上。重启后，应用名、工作区和调用者匹配时可以恢复会话。

托管服务的[工作进程](../../app/src/daemon/worker.py)通过 `Application(daemon_client=...)` 传入客户端，并负责关闭它。`manage_service` 和 `manage_task` 的 Step 直接使用 `ctx.app.daemon`，组件图中无需注册该客户端。独立使用 Wrapper 时，调用方仍可直接传入依赖并管理其生命周期。见[组件隔离测试](../../app/tests/unit/test_components.py)。

## 3. 让代码里的依赖方向和目录一致

### 3.1 已确定初始化时固定 Agent 的角色和工具

**调用时只传任务和运行上下文。** Memory、Dream 和 Project 各用自己的 Wrapper。它们可以共享同一个 Codex 服务，每批使用独立会话。新增一种角色时，在应用组装阶段配置一个独立的 Wrapper。

| 时机 | 负责的工作 |
| --- | --- |
| 组装应用 | [Context 插件](../../reme/plugins/context/components/agent/configuration.py)按 `refs.agent_wrapper` 选择后端配置，为每个助手生成 `agent_wrapper.context_<name>`。角色来自助手的 `system_prompt`，工具由 `job_tools` 指定。组件图管理实例和依赖的生命周期 |
| 开始任务 | [Context Agent](../../reme/plugins/context/components/agent/context.py)调用 `reply()`，传入任务正文、批次标识和允许的路径。当前批次的输入格式和 Skill 目录放在 [read_inbox 的工具说明](../../reme/plugins/context/steps/read_inbox.py)中 |
| 进入模型 | [BaseAgentWrapper](../../app/src/components/agent_wrapper/base.py)通过 `reply_stream()` 统一处理流式和普通回复。每轮只绑定配置中仍启用的工具，并保留可信调用者的身份。后台助手开启隔离会话，关闭原生工具 |
| 执行工具 | 三个 SDK 使用同一份 [BoundTool](../../app/src/core/agent_tools.py) 声明和调用工具。回调检查有效期和固定参数，[ReMe](../../reme/core/tools/binding.py) 取配置与本轮路径授权的交集 |

任务只能收窄权限。正常结束、异常、取消或关闭输出流都会使旧回调失效。重试时重新绑定本轮授权。见[并发与重试用例](../../tests/unit/test_context_tools.py)。

### 3.2 File System 与 Context 解耦

**4.1 已完成。阅读完整性交给提示词。** [`read_inbox`](../../reme/plugins/context/steps/read_inbox.yaml) 提供建议命令和引用信息。助手可以调整 `sed` 的行号、用 `grep` 搜索或用管道筛选，引用时保留原始范围。未调用 `read_inbox`、漏读或输出截断都不会单独阻止写入、变更提醒或确认，也不触发模型重试。整批确认后，漏读的内容不会自动补发。

**4.2 至 4.6 已完成。文件工具统一使用 ReMeFS 权限。** 助手与普通调用执行同一个文件 Job 时，共用同一套[授权规则](../zh/runtime.md#reader)。`job_tools` 决定助手可以调用的工具。Job 配置、`allowed_paths` 和存储权限决定可执行的操作。

- [文件步骤](../../reme/plugins/file_system/steps/base.py)无需查询 Context 的批次状态。Shell、Python 等工具默认可跨会话和项目查阅当前内容。提示词指定目标目录、摘要编辑方式和引用要求。Context 不额外限制命令、读写路径或摘要修改。
- [`view_image`](../../reme/plugins/file_system/steps/operations.py) 可以查看授权范围内的图片。Context 不限制图片清单，也不跟踪图片版本。Skill 和超长输入分片以本次调用的临时只读文件提供。
- [LocalSkillCatalog](../../reme/plugins/context/components/skill_catalog/local.py) 管理 `skill_roots`。后台助手在 `skills` 中按名称选择内置文件，用 `custom/名称` 选择工作区文件。选择了 Skill 时，[Context 在配置阶段](../../reme/plugins/context/components/agent/configuration.py)检查助手是否获准使用已启用的 Shell Job，无需检查具体命令。[工具绑定](../../reme/core/tools/binding.py) 遵守显式路径授权，Shell 只接收本批选中的临时文件及其只读权限。
- 文件改动后沿用已有的[索引更新或失效机制](../zh/indexes/overview.md)。[Context](../../reme/plugins/context/components/agent/run.py) 在模型返回 `completed` 后复核所选轮次的原文，再由[收件箱](../../reme/plugins/context/components/inbox/batch.py)将本批消息移出待办。新到消息留到下一轮。原文变更或过期会阻止确认，已完成的文件改动保留。提醒等非文件工具保留各自的授权和来源校验。

### 3.3 组装时解析依赖，运行时使用解析结果

#### Topic 5.1 已完成，每个 Agent 创建自己的 Inbox

**一个 Agent 拥有一个收件箱。** 应用负责创建 Agent，Agent 确定自己的 ReMeFS 工作目录，并把目录和文件系统传给 Inbox。收件箱随 Agent 创建，配置中无需额外声明 Inbox 组件。Inbox 无需向组件图反查同名 Agent、读取其后端或判断目录归属。

这一点沿用 [2026 年 12 月 27 日 main 的 Remy 配置](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/reme/config/proactive.yaml#L971-L991)。当时 [ChatAgentRuntime](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/reme/components/proactive/runtime/chat.py#L110-L122) 和 [ProactiveAgentRuntime](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/reme/components/proactive/runtime/proactive.py#L216-L230) 在各自的目录初始化不同收件箱，[基类](https://github.com/agentscope-ai/ReMe/blob/02256ff185ab60c0c04fa9a37a33b758ff2ce606/reme/components/proactive/runtime/base.py#L142-L154) 统一管理启动和关闭。

| 角色 | 收到什么 | 由谁确认处理完成 |
| --- | --- | --- |
| 会话、项目和全局记忆助手 | 采集器投递的会话轮次 | Context 在模型完成并复核来源后确认本批 |
| 领域助手 | 插件采集器投递的消息 | Context 依据本批消息 ID 确认 |
| 面向用户的 Remy | 获得授权的后台助手提交的提醒 | Remy 侧按提醒 ID 确认。列出、处理、送达和用户已读分别记录 |

例如，`auto_dream` 从本批记录发现需要关注的事项，向指定的 `remy` 提交提醒。`auto_dream` 完成本批后，Remy 的提醒仍然待处理。Remy 处理后才标记该提醒。一次投递失败不应让后台助手重复整理整批记录。

- 公共基类只管目录、文件系统和 Inbox 的生命周期。批处理、原文复核和任务重试归后台助手。提醒列表、取消、处理状态和渠道回执归 Remy。
- 采集器显式声明接收 Agent，保留空名单只归档。只投递消息时无需启动模型服务。后台助手在启动时绑定角色和工具，有可处理的批次后才调用模型。
- 使用 ReMeFS 业务目录，SDK 的本机 `agent_dir` 继续保存原生会话。提醒队列和后台输入分别持久化，各自有独立的确认条件。
- 删除独立的批处理 Inbox 和 Remy Inbox 组件声明、同名反查及重复目录判断。直接应用新配置，无旧配置兼容和迁移分支。

[BaseAgent](../../reme/plugins/context/components/agent/base.py) 管理 `remefs://agents/<name>/` 和 Inbox 的创建。两个直接子类各自承担以下职责。

- [RemyAgent](../../reme/plugins/context/components/agent/remy.py) 只声明 `inbox_class = ReminderInbox`。外部助手通过 `reminder_inbox` 查询和确认。列出提醒不会改变状态。它没有 AgentWrapper、Skill 或批处理任务。
- [ContextAgent](../../reme/plugins/context/components/agent/context.py) 负责后台整理。它创建 [AgentControl](../../reme/plugins/context/components/agent/control.py) 管理启停、在途任务和持久配置。会话、项目、全局助手分别声明 `HarnessInbox`，领域助手声明 `MessageInbox`。批次参数由 `settings.inbox` 指定。
- [采集器](../../reme/plugins/context/components/connector/harness/base.py) 的 `refs.recipients` 指向后台助手。领域消息采集器以 `refs.recipient` 绑定一个领域助手。Remy 不参与会话采集或后台助手管理。

后台助手通过 `refs.personal` 指向 Remy。应用只给显式配置了提醒权限的助手开放投递入口。下例只列出提醒关系，后台助手的角色和工具仍在各自配置中声明。

```yaml
components:
  context_agent:
    remy:
      backend: remy
    auto_dream:
      backend: dream
      refs:
        personal: remy
```

[按需加载测试](../../tests/unit/test_context_layer.py)验证单独获取提醒只会加载 Remy、文件系统和存储。[跨重启测试](../../tests/unit/test_context_tools.py)验证后台完成后提醒仍待外部助手确认。此次保留外部助手处理提醒的方式，不恢复旧版内置聊天和主动推送。

#### 其他组装边界

- 配置 Skill 时，Context 只检查 Shell 工具授权和启用状态。发布临时文件前，应用仍核对本轮和配置中的路径授权。具体命令由 Shell 在执行时判断，例如禁用 `cat` 后仍可用已授权的 `head` 读取文件。
- `reme/core/application/host.py` 可以调用插件的公开组装函数。插件内部的类型判断和特有规则留在插件内。

#### Topic 5.2 已完成，每个 AgentScope Wrapper 独立管理会话

[AsAgentWrapper](../../app/src/components/agent_wrapper/agentscope/wrapper.py) 按配置名确定会话目录。状态文件、调用者归属记录和过期清理都限定在该目录内。重启后同名 Wrapper 可以恢复会话。每个 Wrapper 用自己的 `session_max_bytes` 限制单个状态文件，初始化时无需比较其他实例的配置。

[隔离测试](../../tests/unit/test_agent_session_options.py)让两个 Wrapper 使用相同的会话 ID 和不同的大小上限。一个清理过期会话后，另一个仍能恢复自己的会话。

### 3.4 让每种状态有明确的存放位置

判断是否需要抽象时，先看谁创建这份状态、谁能修改、什么时候释放。不同生命周期的状态分开后，很多参数传递和重复校验都能省掉。

| 生命周期 | 放在哪里 | 例子 |
| --- | --- | --- |
| 一份部署计划 | `RuntimePlan` 和组件 `Settings` | 已解析的名称、引用、可用后端和路由声明 |
| 一个应用或共享组件 | 创建资源的组件，跨实例共享时按应用和目录管理 | SDK 连接、同目录写锁 |
| 一轮调用 | 绑定好的工具和本轮执行上下文 | 调用者、固定参数、批次标识、取消信号、本轮 Token 用量 |
| 跨重启 | 工作区或 SDK 的持久化目录 | Inbox、游标、会话归属和原始记录 |

#### Topic 6.1 已完成，Token 用量随调用返回

[AgentWrapper](../../app/src/components/agent_wrapper/base.py) 通过 `reply["usage"]` 和流式事件返回用量。应用不保存跨调用累计值，也无需为计数加锁。业务方需要汇总时，每轮取一次最终结果。若提前关闭流，已收到的事件可能只覆盖部分用量。

[Codex](../../app/src/components/agent_wrapper/codex/wrapper.py) 使用 SDK 的会话总量计算本轮差值。[AgentScope](../../app/src/components/agent_wrapper/agentscope/wrapper.py) 把结构化输出的额外模型调用计入同一轮。[Claude Code](../../app/src/components/agent_wrapper/claude_code/wrapper.py) 区分未上报用量和明确上报零值。

#### Topic 6.2 已完成，Claude Code 会话由创建它的 Wrapper 管理

**默认用创建会话的 Wrapper 续聊。**

[Claude Code](../../app/src/components/agent_wrapper/claude_code/wrapper.py) 和 [AgentScope](../../app/src/components/agent_wrapper/agentscope/wrapper.py) 按各自的后端和 Wrapper 配置名划分目录。每个 Wrapper 独立持有会话存储和调用者归属记录。恢复和分叉都检查源会话的归属。Claude Code 的自动续聊只选择当前 Wrapper 和调用者拥有的会话。重启后沿用原配置名和存储位置。

[Claude Code 写入保护](../../app/src/components/agent_wrapper/claude_code/sessions.py)覆盖冲突检查到 SDK 关闭。即使指定外部镜像，SDK 仍会写本地文件，因此新建前同时检查本地和镜像。同一事件循环内，写入同一目标的操作排队执行。临时锁不保存会话内容，也不授予恢复权限。跨进程写入需要存储端协调。

#### Topic 6.3 已完成，本地挂载通过 Ref 共享工作区状态

[LocalWorkspace](../../reme/plugins/file_system/components/storage/local.py) 是 File System 插件内部组件。[组件图](../../app/src/core/component_graph.py) 为同一宿主下的多个 LocalStorage 提供同一个实例。各挂载共享发布锁、资源锁、更新锁和临时文件名集合。不同应用或任务各自创建实例。单独使用 LocalStorage 时，它自动创建和关闭自己的依赖，也可以借用已经启动的实例。

- ReMe 应用在启动组件前独占工作区，等组件和其他服务全部关闭后释放。
- 独立任务打开首个本地挂载时获取工作区锁，最后一个挂载关闭时释放。启动失败也会归还挂载。
- 直接编译和恢复任务计划都会解析默认依赖。只有使用本地存储的组件图才需要 LocalWorkspace。

已删除 `Application.metadata` 和 `TaskContext.metadata` 两个共享字典。单次调用的 `JobContext.metadata`、响应和模型事件中的元数据继续保留。[生命周期测试](../../tests/unit/test_component_lifecycle.py)覆盖按需启动、重试、独立使用和资源释放。

## 4. 目录整理

### Topic 7.1 已完成，框架 Agent 的公共代码

[框架](../../app/src/components/)与[业务插件](../../reme/plugins/)分开。只有多个后端都需要的能力才放入公共目录。

```text
app/src/components/
├── agent/
│   ├── sessions.py              # SDK 存储路径和调用者归属
│   └── tools.py                 # 本轮工具绑定与调用
├── agent_wrapper/
│   ├── base.py                  # 调用接口
│   ├── file_sessions.py         # AgentScope 和 Claude Code 的本地会话
│   ├── agentscope/
│   ├── claude_code/
│   └── codex/
├── codex_app_server/            # 进程、连接、线程和回调
├── as_llm/
└── anthropic_relay/
```

Wrapper、Codex 服务、模型和中继各自的基类直接继承 `BaseComponent`。需要存储的后端调用 [agent_root](../../app/src/core/agent_sessions.py)。导入 Wrapper 或 Codex 服务的基类时，框架[不加载具体后端](../../app/tests/unit/test_imports.py)。应用按配置[加载所选实现](../../tests/unit/test_reme_application.py)。

**复用原 Wrapper 是调用约定。** 两个 Codex Wrapper 共用服务时，默认各自新建会话。普通 Wrapper 只有在配置或调用时指定 `resume` 才会续聊或分叉。后台助手每批创建新会话。服务校验应用、工作区、调用者和工具声明，不额外绑定 Wrapper 名称。续聊和分叉沿用源会话的提示词，切换角色时应新建会话。见[会话与工具测试](../../tests/integration/test_codex_native_tools.py)。

### Topic 7.2 已完成，Context 组件按类型组织

[Context](../../reme/plugins/context/) 与 [File System](../../reme/plugins/file_system/) 使用相同的一级目录。组件类型在自己的目录下提供 `base.py` 和具体实现，Job 入口放在 `steps/`，共享数据结构放在 `schema/`。见[目录约定](application-routes.md#51-两个插件各自负责什么)。

| 组件目录 | 基类 | 实现和分工 |
| --- | --- | --- |
| [agent](../../reme/plugins/context/components/agent/) | `BaseAgent` | Remy 只接收提醒。Memory、Dream 和 Project 通过 `ContextAgent` 执行批次。角色与任务模板和对应的 Python 模块同名 |
| [connector](../../reme/plugins/context/components/connector/) | `BaseConnector` | Harness 监听器和截图采集器收集数据 |
| [resource_store](../../reme/plugins/context/components/resource_store/) | `BaseResourceStore` | HarnessStore 和 SnapshotStore 各自负责写入与过期清理 |
| [skill_catalog](../../reme/plugins/context/components/skill_catalog/) | `BaseSkillCatalog` | LocalSkillCatalog 在每个批次选取需要的 Skill |
| [inbox](../../reme/plugins/context/components/inbox/) | `BaseInbox` | Agent 直接创建自己的收件箱，收件箱无需单独注册 |

以项目记忆为例，[ManageProjectStep](../../reme/plugins/context/steps/manage_project.py) 解析管理请求，[ProjectContextAgent](../../reme/plugins/context/components/agent/project.py) 管理项目目录绑定，[project.yaml](../../reme/plugins/context/components/agent/project.yaml) 定义项目任务。应用预设和插件注册名保持不变。

### Topic 7.3 已完成，内置启动配置从 20 份减到 3 份

[default.yaml](../../reme/builtin/config/default.yaml) 汇总助手、工具、收件人、采集器、模型和调度。[default_as.yaml](../../reme/builtin/config/default_as.yaml) 和 [default_cc.yaml](../../reme/builtin/config/default_cc.yaml) 继承它，只替换模型及其依赖。三份预设默认都不截图。原有的 `_*.yaml` 片段与单功能预设已删除。

只需要文件服务时使用 `ReMe(plugins=["file-system"])`。独立插件和定制部署自行决定启动哪些任务，见[预设选择](application-routes.md#52-预设决定运行内容)。[配置测试](../../tests/unit/test_context_presets.py)覆盖独立加载、自定义采集、投递名单和截图开关。

## 5. 配置和文档应该说明同一套规则

**实现由插件提供，部署由预设选择，数据完整性由代码保证。**

- **明确可组合的范围。** 一次选择一个模型预设。自定义部署在此基础上覆盖参数，或单独声明所需插件。收件人列表整体替换，`config explain` 可核对最终的名单和调度。
- **示例只使用公开接口。** 插件测试按验证目标选择模拟哪一层，框架保留现有的调用和授权流程。

### Topic 8.1 已完成，组件统一构造

框架、两个内置插件和独立的 Auto Finance 插件共用 [BaseComponent](../../app/src/components/base.py) 的四个命名参数。实例名放入 `name`，实现标识放入 `backend`，配置放入 `settings`，依赖放入 `refs`。组件不再从任意关键字中猜测哪些是配置、哪些是依赖。

例如，Codex Wrapper 在 YAML 中引用服务名，独立运行时直接接收已启动的服务对象。关闭 Wrapper 后，外部传入的服务仍然可用。见[构造规则](application-routes.md#组件构造)和[资源归属测试](../../app/tests/unit/test_components.py)。

### Topic 8.2 已完成，同类名称唯一

[注册表](../../app/src/core/registry.py)按类型和短名查找实现。[启动配置](../../app/src/config/plan.py)按同一规则检查实例、Job 和调度。插件声明同名 Job 时，启动前报告冲突名称和双方来源。隐藏其中一个 Job 或调换加载顺序都无法绕过检查。

[Auto Finance](../../plugins/auto-finance/src/reme_auto_finance/plugin.yaml) 直接写 `read_inbox`、`shell` 和 `reminder_outbox`。若部署调整 `shell` 的读写目录，工具仍归 File System。应用不能把另一个实现放到同一个工具名下继承授权。详见[重名测试](../../app/tests/unit/test_registry.py)和[工具权限测试](../../tests/unit/test_reme_application.py)。

### Topic 8.3 已完成，官网与运行时共用提示词和工具定义

[Python 导出脚本](../../github-pages/scripts/reference.py)读取实际配置的角色、任务模板、工具授权和内置 Skill。构建文档时单独安装 Auto Finance，以便展示财经助手。生成过程不启动采集、调用模型或读取用户的任务和自定义 Skill。导出只包含页面所需字段，工作区路径、令牌和模型配置留在进程内。

- Shell 和 Python 的可写、只读说明分别来自[运行时的两种文件权限配置](../../reme/plugins/file_system/steps/execution.py)。先展开部署参数，再生成提示词，因此 Shell 示例里的 `${n:-0}` 保持原文。
- [收件箱说明](../../reme/plugins/context/steps/read_inbox.py)复用会话、普通消息和财经消息的描述逻辑。页面保留原始模板，具体批次的分段说明和 Skill 路径在运行时加入。
- 上传和下载展示[客户端的传输参数](../../reme/plugins/file_system/transfer/client.py)，包括本地路径。服务端只接收工作区一侧的参数。
- [前端](../../github-pages/scripts/agent-reference.mjs)负责翻译界面标签、渲染 Markdown 和展示参数。[中英文页面测试](../../github-pages/tests/generated-content.test.mjs)逐项核对导出内容，并检查测试密钥未进入页面数据。

### Topic 8.4 已完成，插件示例只使用公开接口

仅验证重试和批次确认时，模拟 [Wrapper 的 `reply()`](../../tests/unit/test_context_tools.py) 返回的状态即可。

[邮件插件](../zh/plugins/domain_context_agent.md#verify)还要验证提醒去重。离线测试选用 `default_as`，只替换 AgentScope 公开的 `Agent.reply_stream()`。Wrapper 仍按轮授权，助手通过工具读取消息和发送提醒。前两次都读到 `mail-42`，第二次确认后，第三次跳过。三次运行后分别检查收件箱，每次都只有一条提醒。插件实现与部署预设无关。

## 6. 推荐的调整顺序

| 顺序 | 设计目标 | 如何判断做到了 |
| --- | --- | --- |
| 1 | 历史数据和会话归属独立于启动方式 | 同一工作区切换预设，已到期的副本按相同规则清理，失效待办不触发模型调用。同一应用内的 Wrapper 可共享 Codex 服务，两个应用复用同一份启动计划时各自创建服务 |
| 2 | 初始化时固定角色和工具，每轮绑定授权 | 不同助手共享服务，各自保留角色和工具。跨线程回调保留身份，取消和结束后旧回调失效 |
| 3 | 两个插件各自拥有业务规则 | 文件工具沿用 ReMeFS 授权和索引机制。收件箱确认时复核原文。单独使用文件系统仍可查询已有摘要 |
| 4 | 整理目录、预设和公开示例 | 新增助手只涉及该功能、注册声明和部署选择。清单、wheel、CLI 和中英文参考页使用相同入口 |

每一步都同步修改受影响的调用方、测试、配置和文档。最后一步只处理剩余的结构整理。评审的核心标准是，换一个模型、增加一个助手、切换一次部署，都能预先说清哪些代码应该变化，哪些已保存的数据必须保持不变。
