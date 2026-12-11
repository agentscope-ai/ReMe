# Config：用同一运行框架组合能力

本文的 YAML 是目标结构示例，尚未加入实际配置或 schema，不能直接当作当前可启动配置。示例中的名称与工具协议见 [tool.md](./tool.md)。

## 1. 配置分工

| 位置 | 配什么 |
| --- | --- |
| `reme/config/proactive.yaml` | 本次唯一主配置入口；原地调整 Context Layer 的服务、公共 Job、组件、预设与采集器 |
| `reme/config/proactive_cc.yaml` / `reme/config/proactive_as.yaml` | 沿用现有变体，继续 extends: proactive，只替换 Wrapper 或模型能力 |
| `{reme_agent_dir}/{name}/config.json` | 已创建 Agent 的实际设置、绑定技能、工具、路径映射和主题 |
| `{reme_agent_dir}/{name}/TASK.md` | 用户对该任务的要求，直接读取，不在 JSON 里复制正文 |
| 目标目录的 OVERVIEW.md | 项目、研究或专项任务的背景与主题入口 |
| Connector 持久控制文件 | 采集开关和输出接收者覆盖 |

YAML 提供默认值；已创建任务的持久设置及用户编辑的 TASK.md 为实际依据。新模板只初始化缺失文件，不覆盖用户已修改内容。管理工具返回实际路径和 revision，便于核对。

下方配置包含 Remy Demo。核心服务也可以不配置 Chat Agent：notification_target=null 时仅保存提醒，客户端通过公共工具读取与标记，不经过 Chat 投递。

产品与 Runtime 名称调整为 Context Agent，不新增 reme/config/context.yaml，也不把现有服务启动命令改名。`components/proactive/runtime/context.yaml` 若随 context.py 出现，只是类旁的提示模板，与应用主配置无关。

组件与 workflow 的接线固定遵守下面的规则，详细归属见 [code.md](./code.md)：

| 配置区域 | 定义什么 | 生命周期由谁负责 |
| --- | --- | --- |
| components.agent_runtime | Chat / Context Runtime 的能力、依赖、技能和工具绑定 | Application 启停静态实例；动态实例归 AgentManager |
| components.agent_manager | 预设名单、动态 Agent 管理与允许工具 | Application 启停组件；Manager 只关闭自己创建的实例 |
| components.connector_manager | SSE 来源管理、共享客户端与连接任务 | Application 启停组件；ConnectorManager 关闭自建连接与客户端 |
| components.reminder_store | 跨 Agent 的提醒存储、短 ID 与索引能力 | Application 启停组件；Runtime 仅借用 |
| jobs，backend=base | 单次处理、工具和管理 API 的 Steps | Job 每次创建 Step，用本次 RuntimeContext 执行 |
| jobs，backend=background | Agent 调度、Chat 通知轮询的 Loop Steps | Background Job 提供 stop_event 并监督循环，不由 Manager 再起一套循环 |
| jobs，backend=cron | 截图、Harness、财联社等定时采集 Steps | Cron Job 负责时间与停止，Step 负责本次采集 |

## 2. 四类预设

| 预设 | 默认触发 | 技能 | 上下文位置 |
| --- | --- | --- | --- |
| auto_memory | event | record-memory、hands-up | daily |
| auto_dream | event，按阈值攒批 | consolidate-memory、hands-up | digest 下的 personal / procedure / wiki，各自独立执行 |
| auto_project | event，先按来源路径路由 | consolidate-memory、manage-todo、hands-up | project/{name}，先读 OVERVIEW.md |
| auto_research | event；定时研究可用同预设创建 time 实例 | consolidate-memory、hands-up；附加 Web Search | research/{topic}，先读 OVERVIEW.md |

研究默认 topics=[]，项目默认 projects={}，没有匹配目标就不启动模型。Auto Dream 的物理实例仍按类别隔离，便捷命令通过 memory_scope 选择；不把三类记忆放进同一轮任意修改。

以下示例省略公共 Job 的完整 JSON Schema，只展示主要组件和预设绑定。

```yaml
extends: collector
language: zh
workspace_dir: .reme
resource_dir: resource
daily_dir: daily
digest_dir: digest
project_dir: project
research_dir: research
reme_agent_dir: reme_agents

jobs:
  run_context_agent:
    backend: base
    enable_serve: false
    steps:
      - backend: context_agent_step
        agent_manager: default

  agent_manager_loop:
    backend: background
    enable_serve: false
    steps:
      - backend: agent_manager_loop_step
        agent_manager: default

  list_locations:
    backend: base
    parameters:
      type: object
      additionalProperties: false
      properties:
        offset: {type: integer, minimum: 0, default: 0}
        limit: {type: integer, minimum: 1, maximum: 100, default: 5}
        device_id: {type: string, format: uuid}
        snapshot: {type: string}
    steps:
      - backend: location_list_step

  process_chat_notifications:
    backend: base
    enable_serve: false
    steps:
      - backend: process_chat_notifications_step
        agent_runtime: Remy
        agent_manager: default

  submit_notice:
    backend: base
    enable_serve: false
    parameters:
      type: object
      additionalProperties: false
      properties:
        action: {type: string, enum: [send, skip]}
        content: {type: string, minLength: 1, maxLength: 100000}
      required: [action]
    steps:
      - backend: submit_notice_step
        agent_runtime: Remy

  chat_notifications_loop:
    backend: background
    enable_serve: false
    steps:
      - backend: chat_notifications_loop_step
        agent_runtime: Remy
        agent_manager: default

components:
  reminder_store:
    default:
      backend: local

  agent_runtime:
    Remy:
      backend: chat
      agent_wrapper: default
      skills: [manage-context-agent, manage-connector, manage-todo]
      job_tools: [manage_context_agent, manage_connector, manage_todo, list_locations]

    auto_memory: &context_event
      backend: context
      agent_type: event
      agent_wrapper: default
      reminder_store: default
      notification_target: Remy
      enabled: true
      skills: [record-memory, hands-up]
      job_tools:
        - read_inbox_once
        - read_task
        - read_recent_memory
        - search_workspace
        - manage_reminder
      max_batch_events: 2
      max_local_search_calls: 3
      initial_task: |
        记录与我有关的新事实、项目进展、更正和决定，跳过重复内容。
        保留必要的时间和来源，区分事实、推断和未确认信息。
        有重要进展或需要我决定时再提醒。

    auto_dream_personal: &dream_context
      <<: *context_event
      memory_scope: personal
      skills: [consolidate-memory, hands-up]
      job_tools:
        - read_inbox_once
        - read_task
        - list_memory
        - search_workspace
        - manage_reminder
      max_batch_events: 30
      event_trigger: {pending_turns_threshold: 20, max_interval_hours: 6}
      initial_task: |
        更新仍有用的个人背景、偏好和长期要求，写清适用范围。
        清理被更正或撤回的信息，不把临时要求扩大为永久偏好。
        普通整理保持静默；需要我决定或有实质变化时提醒。

    auto_dream_procedural:
      <<: *dream_context
      enabled: false
      memory_scope: procedure
      initial_task: |
        保留已验证、可复用的方法，写清前提、步骤、验证结果和失败边界。
        未验证的尝试不能写成有效方法。
        普通整理保持静默。

    auto_dream_wiki:
      <<: *dream_context
      memory_scope: wiki
      initial_task: |
        整理有依据的知识，保留背景、条件、版本和证据摘要。
        区分事实与推断，清理重复或失效内容；普通整理保持静默。

    auto_project:
      <<: *dream_context
      memory_scope: project
      projects: {}
      skills: [consolidate-memory, manage-todo, hands-up]
      job_tools:
        - read_inbox_once
        - read_task
        - list_memory
        - search_workspace
        - manage_todo
        - manage_reminder
      todo_permissions: [read, update_progress, set_in_progress]
      initial_task: |
        先读本项目 OVERVIEW.md，维护项目概况、主题记忆和已有待办进展。
        新增、关闭或调整待办需要明确授权；否则给出建议。
        有阻塞、重要进展或需要我决定时提醒。

    auto_research:
      <<: *dream_context
      memory_scope: research
      topics: []
      initial_task: |
        先读当前主题 OVERVIEW.md，再按要求整理有依据的新进展。
        必要时检索原始资料，区分发布时间和事件发生时间。
        将新信息与已有结论对照更新，值得我关注或决定时提醒。

  agent_manager:
    default:
      backend: local
      reminder_store: default
      runtimes:
        - auto_memory
        - auto_dream_personal
        - auto_dream_procedural
        - auto_dream_wiki
        - auto_project
        - auto_research
      allowed_job_tools:
        - read_inbox_once
        - read_task
        - read_recent_memory
        - list_memory
        - search_workspace
        - manage_reminder
        - manage_todo
        - manage_next_wakeup

  connector_manager:
    default:
      backend: local
      agent_manager: default
```

以上是对现有 proactive.yaml 的修改片段，不是删掉当前 Wrapper、客户端、服务和采集配置后另起一套。现有 run_chat_agent 和采集 Cron Jobs 继续按需保留；Context 处理 Job 从 run_proactive_agent 改为 run_context_agent，scheduler.py 调用方同步修改。

`max_local_search_calls=3` 在此用于技能渲染与运行观察。是否能强制限制原生搜索取决于 Wrapper，不能只改这个数值就认为 Shell 次数已受控。

研究的 ReMe 联网检索工具采用已有的 dashscope_search，按需注册和显式绑定，不用一个能力开关代替实际工具配置。具备 DASHSCOPE_API_KEY 后，可在同一 proactive.yaml 中补上下面的片段：

```yaml
jobs:
  dashscope_search:
    backend: base
    enable_serve: false
    parameters:
      type: object
      additionalProperties: false
      properties:
        query: {type: string, minLength: 1}
      required: [query]
    steps:
      - backend: dashscope_search_step
        model: qwen3.8-flash
        api_key: ${DASHSCOPE_API_KEY:-}
        search_strategy: turbo
        timeout: 60

components:
  agent_runtime:
    auto_research:
      job_tools: [read_inbox_once, read_task, list_memory, search_workspace, manage_reminder, dashscope_search]
  agent_manager:
    default:
      allowed_job_tools: [read_inbox_once, read_task, read_recent_memory, list_memory, search_workspace, manage_reminder, manage_todo, manage_next_wakeup, dashscope_search]
```

该片段是对已有配置相应键的合并，不在一个 YAML 文档里重复声明根 jobs/components。列表字段按完整列表替换，所以保留原允许工具再追加检索工具。未配置这项工具时不把它放进研究 Agent 的 job_tools，也不声称已使用 ReMe 联网检索；材料不足按任务要求说明。

位置工具由现有 location_list Job 改名为 list_locations，复用 location_list_step 和 location 组件，同步前台 Chat 及客户端绑定，移除旧 Job 名。通知提交工具统一为 submit_notice，注册为私有 Job，只有 Chat 通知流程执行时才动态绑定，不加入前台或 Context Agent 的允许工具集合。dashscope_search 保留现有工具名。完整绑定矩阵见 [tool.md](./tool.md)。

## 3. 项目映射与研究主题

项目映射示例：

```yaml
projects:
  reme:
    - /Users/yuli/workspace/ReMe
    - C:/work/ReMe
  qwenpaw:
    - /Users/yuli/workspace/QwenPaw
```

匹配事件中的原始 metadata.working_directory，按目录边界和最长匹配路由。不能把工作区下 resource 文件的保存路径拿来判断项目，也不要求这些来源路径在服务端存在。来源路径校验沿用当前 POSIX/Windows 规则。

研究主题是数组，每项有稳定的目录名和一句要求：

```yaml
topics:
  - name: ai_agents
    description: 关注 Agent 工具与框架的重要进展
    sources: [finance_news, custom_research]
    keywords: [Agent, 智能体]
```

name 作为目录身份；description 可以更新，不因此更名目录。sources、keywords 是可选的代码路由条件：先检查来源，再按关键词任一命中；未配置关键词则不做关键词筛选。多主题命中时按“事件+主题”分别排队，一轮只绑定一个目录。

人工投递也可在事件 metadata.topic_name 中指定已配置主题；这是显式寻址，仍须通过任务可见主题和事件权限校验。没有指定时按 sources/keywords 路由；没有 sources 限制表示接受所有来源。过滤过严会漏消息，创建任务时应把条件写清楚。

定时研究按启用的主题分别执行。新增或删除 topics 项目只改变后续调度与路由，不自动清除已有主题文件；当前批次保持已固定的目标。

## 4. 定时、一次性与自主继续

| 类型 | 设置 | 技能与结束方式 |
| --- | --- | --- |
| 外部事件 | agent_type=event | 按 Inbox 触发；没有事件不启动模型 |
| 固定日程 | agent_type=time、schedule | 默认 record-memory + hands-up；按每次计划时间分别去重 |
| 严格一次 | agent_type=interval、interval_minutes=null、allow_continue=false | 成功后完成；失败重试 |
| 按需继续 | agent_type=interval、interval_minutes=null、allow_continue=true | 默认 OVERVIEW.md + consolidate-memory + hands-up；可申请下次执行，否则完成 |
| 持续跟进 | agent_type=interval、interval_minutes 为正整数 | 沿用默认分钟间隔；manage_next_wakeup 可临时改为秒级延迟或结束 |

first_delay_minutes 沿用当前首次等待语义。allow_continue 仅适用于 interval_minutes=null；循环任务已经允许调整下一轮，无需再设置这个开关。能够自主跟进的任务绑定 manage-next-wakeup 和对应私有工具。

Time 与 event 仍是两种明确的接入策略。要在同一研究主题上同时做定时整理和消息跟进，可以用同一 preset 创建独立 time 实例，并共享目标主题文件；同目录修改由现有路径锁和版本检查处理。不要把外部 SSE 事件直接发给只接受时间触发的 Agent。

专项任务示例，参数传给 manage_context_agent：

```json
{
  "action": "create",
  "agent_name": "release_watch",
  "preset": "custom",
  "agent_type": "interval",
  "first_delay_minutes": 0,
  "interval_minutes": null,
  "allow_continue": true,
  "memory_scope": "task",
  "skills": ["consolidate-memory", "hands-up", "manage-next-wakeup"],
  "task_description": "检查本次发布。未完成时自行安排下次检查；健康验证通过、确认失败或到截止时间时，说明结果并结束。"
}
```

create 时还需提供实际资料来源、截止时间及背景，可用 initial_overview 初始化任务 memory/OVERVIEW.md。工具绑定按所选技能补齐并校验，不从文字中猜测资料位置。没有结束条件的任务不能声称可以自主判断何时完成。

## 5. Connector 配置

保留当前 Connector 采集方式与 remote_client 配置，调整输出接收者即可。例如 Codex 和 Claude Code 的 dialogue 输出可以通知 auto_memory、auto_project、auto_dream_personal 和 auto_dream_wiki；带工具轨迹的 trace 输出仅在启用 procedural 整理时接入。

截图默认只通知 auto_memory。财联社继续使用现有 finance_news 采集实现，输出可通知事件型 auto_research，供相关主题按条件筛选；Web Search 用于补充资料与核实来源。

管理返回的 output_dict 表达各输出的接收者和上传配置。`runtime_names` 决定通知谁，`remote_client` 决定是否上传；接收者为空仍可上传。暂停收集、调整接收者都保留已采集待投递内容。

采集器每次启动扫描当时已有状态作为基线，不补采启动前历史；之前已采集且尚未成功投递的 pending 批次继续恢复。这里要区分“本次启动前的历史”和“以前已收下的待投递数据”。

## 6. 能力授权与服务暴露

技能要求的私有工具由配置校验绑定，缺失时显式报错；自定义 Agent 只能获得 Manager 允许名单中的工具。创建任务不能通过 injected kwargs 覆盖目录、提醒目标或权限。

Todo 的后台权限通过 todo_permissions 配置，由 Step 执行检查。上下文检索范围在运行时绑定，不能由模型的 search filter 放宽。原生 Shell、网络与图片能力按 Wrapper 实际支持检查，不把提示词当成安全隔离。

公共 Job 包括 manage_context_agent、manage_connector、manage_todo、manage_reminder、send_inbox、read_inbox、send_reminder 和四个预设管理门面。只依赖本轮身份的私有工具设置 enable_serve=false；manage_reminder 的 Agent 工具视图仅提供 read/add，客户端才可 mark_read。后台调度 Job 保持内部，统一遵守 enabled、服务 Job allowlist、MCP 不公开 Stream Job 的规则。

通知窗口、P0/P1/P2 调度和 Chat Agent 的收件处理继续沿用现有机制。更改提醒条件写 TASK.md，更改“什么时候可以展示”写通知窗口，两者不要混成同一个设置。
