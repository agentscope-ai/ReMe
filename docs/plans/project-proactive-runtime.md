# Project Proactive Runtime 重构方案与改动清单

本文整理已确认的产品行为、源码改动、工作区结构和验收要求，作为后续实施依据。

- 分析仓库：`/Users/yuli/workspace/ReMe2`。
- 对照版本：目标分支 `refactor/proactive-output-routing-and-dream` 的 `948f4454`，整理日期：2026-12-07。
- 文档先用于确认方案，随后用户已授权按此方案开发；源码实现不自动改动实际运行中的个人工作区。
- 下文的「新增」「修改」「删除」标记相对上述基准版本的交付范围，实际文件以当前源码为准。
- 路径示例中的 `<workspace>` 是 ReMe 配置的工作区，不是代码仓库，也不是 Codex/Claude Code 的原始工作目录。

## 1. 最终要实现什么

把原先集中跟进 Notebook 的 `todo_follow_up` runtime，改为每个项目有自己的文件记忆和一个事件型 proactive runtime。

每个项目在 `project/{project_name}/` 下保存项目描述、待办、已关闭待办、想法和主题文档。Agent 根据新增事件持续完善这些文件，处理方法沿用 auto-dream 的原则：先读来源和已有内容，再更新、合并、创建或删除主题，最后检查并判断是否提醒。

项目描述可以从空文件开始，不要求用户在创建项目时填写简介。项目范围和描述随着后续对话逐步建立、修正和完善。

### 1.1 已确认的要求

| 项目 | 最终约定 |
| --- | --- |
| 项目目录 | 新增与 `daily`、`digest` 同级的 `project`，根目录可通过 `project_dir` 配置。 |
| 项目工作区 | `project/{project_name}/`。 |
| 项目描述 | 文件名为 `PROJECT.md`，不使用 `overall.md`。初始为空，由 Agent 持续完善。 |
| 任务要求 | 保留 runtime 的 `TASK.md`，与项目描述分开。 |
| 默认任务内容 | 预置 runtime 在 `proactive.yaml` 中通过现有 `initial_task` 提供。 |
| 结构化记录 | 预置 `todo.jsonl`、`done.jsonl`、`idea.jsonl`，初始均为空。 |
| 主题记忆 | 其他 `*.md` 由 Agent 按需新增、修改、合并和删除。 |
| 记忆内容标准 | `memory-dream` 和 `project-memory` 都持续维护对应范围的长期记忆；Markdown 结构清楚、简洁但完整、使用大白话。 |
| Runtime | 每个项目绑定一个现有事件型 proactive runtime，命名约定为 `auto_project_{project_name}`，不增加新的触发类型。 |
| Skill | 使用新增的 `project-memory` 和改造后的 `manage-notebook`。 |
| 来源匹配 | 使用 `path_keywords: list[str]`，默认 `[]`；字符串包含匹配，忽略大小写。 |
| 空匹配列表 | 对已接入的 Codex/Claude Code 来源不做目录过滤，全部作为候选信息。 |
| 内容相关性 | 路径匹配后，Agent 仍判断内容是否与项目有关，无关就跳过。 |
| 已有 Todo 进展 | Agent 可以自主维护有依据的进展。 |
| 新增 Todo、Idea、关闭 Todo | 默认先提醒用户决策，这条规则放在 skill 中，不增加审批状态机或后台专属写入限制。 |
| 待决策建议 | 通过提醒表达，不在 `PROJECT.md` 增设「待确认事项」，也不增加建议队列文件。 |
| 提醒 | 只在需要用户决策或有值得同步的实质变化时提醒；无事、小事和普通整理保持静默。 |
| 静默工具调用 | 最后调用 `submit_summary`；不提醒时 `messages` 传空字符串。 |
| 默认项目 | 项目名为 `reme`，在 `proactive.yaml` 中增加 runtime `auto_project_reme`，匹配关键词为 `workspace/ReMe`。 |
| 旧实现 | 删除旧 Notebook proactive 的配置、专属逻辑、测试和文档引用，不做兼容、双写和迁移。 |

### 1.2 为了保持简单，本次不增加的机制

不增加项目描述必填要求、固定的项目描述章节、待确认事项数据库、审批 ID、审批状态机、后台写入角色权限系统、按项目重复采集原始会话的采集器、旧文件格式适配器或自动迁移脚本。

现有工作区路径安全、文件锁、原子写入、文件版本检查、Inbox/Outbox 和收据机制继续使用。内容相关性、信息价值、是否建议新增任务以及提醒重要性由 Agent 判断，不宣称这些判断由代码保证。

## 2. 当前实现与需要替换的部分

本节用于区分真实存在的旧实现与计划新增的能力。

| 当前实现 | 目前位置或行为 | 重构后的处理 |
| --- | --- | --- |
| `notebook_dir` | `ApplicationConfig` 中默认 `notebook`。 | 删除这个配置字段，使用 `project_dir`。 |
| 集中 Notebook 存储 | `notebook/todos.json`、`notebook/ideas.json`，使用 JSON 数组。 | 改为每项目的三个 JSONL 文件。 |
| 集中归档 | `notebook/archive/`，包含归档数组和编号分片。 | 删除旧分片逻辑；关闭 Todo 放在项目的 `done.jsonl`。 |
| `RecordStore` | `reme/steps/proactive/tools/_notebook_store.py`。 | 删除旧实现，替换为服务项目目录的共享文件工具。 |
| `todo_follow_up` | `proactive.yaml` 中的全局 Notebook 跟进 runtime。 | 删除，增加预置项目 runtime `auto_project_reme`。 |
| 自动写入标记 | `_automatic_notebook` 控制后台只能改少数字段。 | 删除标记和检查分支，业务决策规则写在 skill 中。 |
| Notebook skill 的后台章节 | 同时描述 CRUD 和后台如何跟进、如何通过 daily 提醒。 | 保留通用 Notebook 操作；项目维护和提醒流程移入新 skill。 |
| 创建管理 skill | 参数和示例不知道项目绑定，仍有旧 Notebook 跟进示例。 | 增加项目参数、创建、接入、修改匹配规则的流程。 |
| 目录匹配 | 当前没有项目级匹配参数。 | 根据来源原始 `cwd` 做忽略大小写的包含匹配。 |
| 对话输入包 | 一个可读对话资源包可能包含多个工作目录。 | 形成可按 `cwd` 独立筛选的投递单元。 |
| 项目发现 | 从 Todo/Idea 记录汇总项目，没有记录的项目不可见。 | 从实际项目目录发现，空项目也返回。 |
| Markdown 检查 | 已有 record 和 digest 两种检查场景。 | 复用检查器，增加项目场景，允许初始空 `PROJECT.md`。 |
| 搜索与索引 | 默认关注 daily 和 digest；runtime 搜索范围只识别 digest 类别。 | 项目 Markdown 加入索引，项目 runtime 的记忆搜索默认限定本项目。 |

当前没有独立存在的 `run_proactive_notebook` 实现需要删除；不能根据历史名称再造一个待删文件。实施时清理真实存在的旧预置、上下文标记和引用，继续使用统一的 `run_proactive_agent`。

## 3. 工作区目录树与文件归属

### 3.1 重构后的完整关系

以下列出与本次功能有关的工作区文件。现有框架文件用于说明归属，不表示需要重写这些机制。

```text
<workspace>/
├── daily/                                      [保留] 其他任务的每日记录
├── digest/                                     [保留] auto-dream 长期记忆
│   ├── personal/
│   ├── procedure/
│   └── wiki/
├── project/                                    [新增] 配置项 project_dir 的默认值
│   ├── reme/                                   [新增] 默认项目工作区
│   │   ├── PROJECT.md                          [新增] 初始为空，Agent 持续完善项目描述
│   │   ├── todo.jsonl                          [新增] 未关闭 Todo，每行一个完整记录
│   │   ├── done.jsonl                          [新增] 已关闭 Todo，保留原 ID 和进展
│   │   ├── idea.jsonl                          [新增] Idea 及其归档状态
│   │   ├── architecture.md                    [按需新增] 示例主题，由 Agent 维护
│   │   └── mobile_connection.md               [按需新增] 示例主题，由 Agent 维护
│   └── <another_project>/                     [按需新增] 各项目独立的一套文件
│       ├── PROJECT.md
│       ├── todo.jsonl
│       ├── done.jsonl
│       └── idea.jsonl
├── reme_agents/                                [保留] 框架管理的 runtime 配置与运行状态
│   ├── Remy/                                  [保留] 用户交互与提醒接收
│   │   ├── MEMORY.md
│   │   ├── sessions.jsonl
│   │   ├── inbox/
│   │   └── outbox/chat/
│   ├── auto_project_reme/                     [新增实例] 默认项目 runtime
│   │   ├── config.json                        [现有机制] 保存项目绑定、匹配规则及执行设置
│   │   ├── TASK.md                            [现有机制] initial_task 创建，不覆盖用户修改
│   │   ├── event_batch.json                   [现有机制] 执行前保存本次触发选中的输入，失败和重启后继续处理
│   │   ├── sessions.jsonl                     [现有机制] 模型会话引用
│   │   ├── inbox/
│   │   │   ├── .lock                          [现有机制] runtime 独占运行锁
│   │   │   ├── inbox_unread.jsonl             [现有机制] 待处理输入
│   │   │   └── inbox_read.jsonl               [现有机制] 已处理输入与收据
│   │   ├── outbox/notifications/              [现有机制] 有内容的提醒才创建通知记录
│   │   └── skills/.generated/                 [运行时临时生成] 不作为用户记忆
│   │       ├── project-memory/SKILL.md
│   │       └── manage-notebook/SKILL.md
│   ├── auto_memory/                           [保留]
│   ├── auto_dream_personal/                   [保留]
│   ├── auto_dream_procedural/                 [保留]
│   └── auto_dream_wiki/                       [保留]
├── resource/                                   [保留] 一次采集、多个接收方复用
│   ├── codex_trace/                           [保留] 原始可回查 JSONL
│   ├── codex_dialogue/                        [修改] 可按 cwd 筛选的可读对话
│   ├── claude_code_trace/                     [保留] 原始可回查 JSONL
│   └── claude_code_dialogue/                  [修改] 可按 cwd 筛选的可读对话
└── metadata/                                   [保留] 可重建索引和内部运行数据
    ├── proactive/connectors/                  [现有机制] 来源接收方等配置
    └── project/                               [按写入需要创建] JSONL 提交恢复信息
        └── pending.json                       [临时] 共用项目写锁，跨文件提交完成后删除
```

`architecture.md`、`mobile_connection.md` 是后续可能形成的主题，不是预置文件。新建项目只创建四个业务文件，不预造主题内容和目录层级。

`.generated` 下的 skill 文件沿用现有临时生成和清理机制，不能把目录树理解为每次运行后都永久存在这些文件。运行状态、内部提交记录和索引不放入 `PROJECT.md`。

### 3.2 `TASK.md` 与 `PROJECT.md` 的区别

| 文件 | 回答的问题 | 初始内容 | 后续维护 |
| --- | --- | --- | --- |
| `reme_agents/<agent_name>/TASK.md` | 这个 Agent 做什么、按什么原则工作、何时提醒？ | 默认项目来自 YAML 的 `initial_task`；动态创建来自 `task_description`。 | 按现有任务编辑流程由用户或 Remy 调整，后台不自行改写自己的职责。 |
| `project/<project_name>/PROJECT.md` | 这个项目是什么，已经了解到哪些背景？ | 空文件。 | Agent 根据对话和其他事件持续完善。 |
| 项目主题文档 | 某个具体话题有哪些可复用的信息？ | 按需创建。 | Agent 按 auto-dream 原则维护。 |
| 三个 JSONL 文件 | 项目有哪些 Todo、已关闭 Todo 和 Idea？ | 空文件。 | 通过 Notebook 工具读写，Agent 也可以调用同一工具。 |

`PROJECT.md` 不要求固定的大纲，不要求创建时填写目标、阶段或简介，也不设「待确认事项」栏目。Agent 可以根据项目实际内容自然组织描述和相关主题链接。后续确认的新决定可以体现在项目描述中，尚未确认的建议不能写成已经确定的项目要求。

「持续更新」表示每轮读取、根据有价值的新信息修订，不表示没有新信息时也必须修改文件。

### 3.3 旧工作区数据如何处理

```text
<workspace>/notebook/                           [旧数据保留；新实现不再读写]
├── todos.json
├── ideas.json
└── archive/
    ├── todos.json
    ├── todos_0001.json
    ├── ideas.json
    └── ideas_0001.json

<workspace>/reme_agents/todo_follow_up/          [旧 runtime 文件保留，不继续自动执行]
├── config.json
├── TASK.md
├── inbox/
└── ...
```

删除代码和旧预置不等于删除磁盘上的用户文件。本次不自动复制、转换或删除旧 Notebook 数据，不提供旧格式兼容读取，不把历史数据塞进新项目目录。

部署切换时，需要使用现有任务管理流程停止并退役旧 `todo_follow_up`，同时移除来源中的旧接收方。仅从 YAML 删掉预置还不够：现有 runtime 注册表会从保留的 `config.json` 发现历史任务。退役动作在实际切换时显式执行，不写进新代码作为启动迁移或按特殊名称分支的兼容机制。

## 4. 项目创建、更新和生命周期

### 4.1 应用配置

新增 `ApplicationConfig.project_dir`，默认值为 `project`，要求为规范的工作区相对目录。加入 `workspace_directories`，应用启动时创建根目录。

删除旧 `notebook_dir` 字段及其消费逻辑。旧字段不再控制任何存储位置，不增加自动重定向到 `project_dir` 的行为。

### 4.2 Runtime 新参数

| 参数 | 类型及默认值 | 创建 | 修改 | 含义 |
| --- | --- | --- | --- | --- |
| `project_name` | `str \| None = None` | 可选 | 创建后固定 | 项目绑定，决定 `project/<project_name>/`。为空时是普通 runtime。 |
| `path_keywords` | `list[str] = []` | 可选 | 可更新 | 原始工作目录的匹配关键词，只用于项目的 Codex/Claude Code 输入筛选。 |

项目绑定使用事件型 runtime。`agent_type` 的枚举仍为 `event`、`time`、`interval`，不增加 `project` 类型。

项目名应通过共享的安全目录名校验，复用现有 runtime 名称的字母、数字、中文、下划线和连字符规则，拒绝路径分隔符、`.`、`..` 以及平台保留名称。

项目 Agent 使用 `auto_project_{project_name}` 的命名约定。例如，默认项目 `reme` 对应 `agent_name=auto_project_reme`，项目目录为 `project/reme/`，任务文件为 `reme_agents/auto_project_reme/TASK.md`。实际名称不带花括号，并遵守现有 Agent 名称长度等限制。

runtime 名和项目名仍是两个字段，创建请求显式填写 `project_name`。命名约定用于识别和管理，不根据 `auto_project_` 前缀或某个特殊名称推断项目绑定、触发类型和工具能力。

实现中检查一个有效项目只绑定一个未删除的项目 runtime。已有项目文件可以与新绑定复用，不能因绑定初始化而覆盖已有内容。

### 4.3 创建时的动作

管理 Agent 先调用 list 查看已有项目 runtime，取得 task_path，再读取合适的 TASK.md，默认可参考 reme_agents/auto_project_reme/TASK.md。list 提供文件路径，不内联正文。调整为新项目的任务要求后通过 task_description 创建；不存在合适任务时按用户要求编写，不要求用户先填写项目描述。

1. 校验请求和项目绑定，沿用现有注册、生命周期与工具 allowlist 校验。
2. 若绑定项目，以仅缺失时创建的方式准备项目目录和四个空文件。
3. 沿用现有方式创建 runtime 的 `TASK.md`、配置和运行资源。
4. 返回可查看的 runtime 状态，状态包含 `project_name` 和 `path_keywords`。
5. 管理工作流把新 runtime 接入两路可读对话来源，并核对来源配置。

项目初始化应幂等。失败重试可以补齐缺少的空文件，但不能清空用户已经写入的 `PROJECT.md`、Todo、Idea 或主题文档。

普通 Notebook 操作仍可使用没有绑定 runtime 的项目；有项目文件不等于必须创建 Agent。之后为该项目创建 runtime 时直接复用已有内容。

### 4.4 动态接入由现有管理流程完成

保持 Connector 的接收名单是显式配置。动态创建的完整流程为：

1. `manage_proactive_runtime action=create` 创建项目 runtime。
2. `manage_connector action=list` 读取当前来源及各输出的完整接收名单。
3. 把新 runtime 合并到 `codex_dialogue` 和 `claude_code_dialogue` 的接收方，分别调用已有 `update` 接口。
4. 回读来源和 runtime 状态，确认接入完成。

这一流程写入 `manage-proactive-runtime` skill；Studio 创建项目时复用同样的接口顺序。底层创建 API 不暗中向所有项目广播事件，不覆盖其他 runtime 的接收配置，不增加订阅事务管理器。

如果接入失败，项目和 runtime 保留，界面或 Remy 如实说明接入未完成，允许重试原来的来源配置步骤。不能把「任务已经创建」误报成「已经开始收到信息」。采集开关仍由现有来源配置控制，创建项目不擅自改变用户关闭的采集开关。

默认 `auto_project_reme` 的接收方直接在预置配置中声明，因此首次正常启动后不依赖额外的人工订阅步骤。

### 4.5 更新、暂停、删除与恢复

- `update` 可以修改 `path_keywords`，省略时保留原值，传 `[]` 清除目录过滤；匹配条件用于后续新投递，不自动重放历史。
- 已入 Inbox 的事件按原来接收结果处理，修改规则不倒回清洗队列。
- `project_name` 固定，不通过更新参数把运行中的 Agent 切到另一份项目记忆。
- 暂停沿用现有 runtime 行为，不引入新的采集和调度机制。
- 删除 runtime 保留项目文件、任务文件和运行历史；管理工作流从共享来源接收名单中移除该 runtime。
- 恢复沿用现有同名恢复方式，并重新核对来源接入；不把历史输入全部重放一遍。

### 4.6 管理接口示例

以下为实施后的请求契约示例，不表示当前版本已经支持新字段。这里使用项目 `demo` 和 Agent `auto_project_demo`，避免与预置项目重名。

创建项目 runtime，项目描述仍为空：

```json
{
  "action": "create",
  "agent_name": "auto_project_demo",
  "agent_type": "event",
  "project_name": "demo",
  "path_keywords": ["workspace/MyApp"],
  "skills": ["project-memory", "manage-notebook"],
  "job_tools": [
    "list_project_memory",
    "manage_notebook",
    "search_workspace",
    "check_markdown",
    "submit_summary"
  ],
  "event_trigger": {
    "pending_turns_threshold": 20,
    "max_interval_hours": 6
  },
  "task_description": "持续维护 demo 项目的描述、主题记忆和已有 Todo 进展。新增 Todo、新增 Idea、关闭 Todo，先提醒用户决策。只有需要决策或有值得同步的实质变化时提醒，其他情况提交空 messages。"
}
```

接下来通过 `manage_connector action=list` 获得当前输出接收名单，再合并 `auto_project_demo`。例如，假定回读结果中 Codex 可读输出原有四个接收方，更新请求为：

```json
{
  "action": "update",
  "source_id": "preset:codex_dialogue_cron",
  "outputs": {
    "codex_dialogue": [
      "auto_memory",
      "auto_project_reme",
      "auto_dream_personal",
      "auto_dream_wiki",
      "auto_project_demo"
    ]
  }
}
```

Claude Code 使用相同的合并过程，来源为 `preset:claude_code_dialogue_cron`，输出为 `claude_code_dialogue`。实际接收方以回读结果为准，不能复制示例而覆盖用户其他订阅。

更改目录关键词：

```json
{
  "action": "update",
  "agent_name": "auto_project_demo",
  "path_keywords": ["workspace/MyApp", "research/demo"]
}
```

取消目录过滤：

```json
{"action": "update", "agent_name": "auto_project_demo", "path_keywords": []}
```

查看状态：

```json
{"action": "status", "agent_name": "auto_project_demo"}
```

状态中的 `directory` 仍指向 `reme_agents/auto_project_demo/`；项目名为 `demo`，项目记忆位于配置的 `project_dir/demo/`。两种目录的含义不能混用。

## 5. 默认 `auto_project_reme` 配置和 `TASK.md`

### 5.1 预置配置的目标形态

下面是后续实施时需要落入 `proactive.yaml` 的相关片段，现阶段尚不能作为已实现配置直接运行。共享项可以沿用现有 YAML anchor，关键是覆盖项目 runtime 的 skill、工具和任务内容。

```yaml
project_dir: project

components:
  agent_runtime:
    auto_project_reme:
      backend: proactive
      agent_type: event
      agent_wrapper: default
      notification_target: Remy
      enabled: true
      project_name: reme
      path_keywords: [workspace/ReMe]
      skills: [project-memory, manage-notebook]
      job_tools:
        - list_project_memory
        - manage_notebook
        - search_workspace
        - check_markdown
        - submit_summary
      max_batch_events: 30
      event_trigger:
        pending_turns_threshold: 20
        max_interval_hours: 6
      initial_task: |
        持续维护 ReMe 项目的记忆。
        使用 project-memory 和 manage-notebook 技能消化新增事件，
        逐步完善 PROJECT.md、主题文档和已有 Todo 的进展。
        PROJECT.md 初始可以为空，根据对话中有依据的信息逐步建立项目描述。
        新增 Todo、新增 Idea、关闭 Todo，先提醒用户决策。
        只有需要用户决策或有值得同步的实质变化时才提醒。
        没有需要提醒的内容时，调用 submit_summary，messages 传空。
```

批处理参数复用现有 auto-dream 的默认值，不增加项目专属调度器。只在有待处理输入时按现有批处理规则运行，不能把每六小时理解为没有事件也要空跑一次。

`initial_task` 使用现有创建机制，只在缺少 `TASK.md` 时写入。配置模板变化不覆盖实际任务文件。runtime 每轮读取实际 `TASK.md`。

动态创建继续通过 `task_description` 写入任务要求，不增加 `default_task` 或项目简介参数。管理 skill 在创建时填写简洁、有效的任务要求；`task_description` 不作为 `PROJECT.md` 的初始正文。

### 5.2 还需要同步的配置

- `agent_manager.runtimes` 删除 `todo_follow_up`，加入 `auto_project_reme`。
- `agent_manager.allowed_job_tools` 加入 `list_project_memory`，保留其他项目需要的工具。
- 删除 `runtime_defaults` 和旧预置中的 `_automatic_notebook` 注入。
- `collector.yaml` 的两路可读对话接收名单用 `auto_project_reme` 替换旧 `todo_follow_up`。
- 原始 trace 输出保留自己的接收配置，不能把可读对话的变更错误地套到 trace 上。
- `proactive_cc.yaml`、`proactive_as.yaml` 验证继承结果，不复制一份新的项目默认配置。
- Remy 保留 `manage-proactive-runtime`、`manage-connector`、`manage-notebook`，按需给项目创建流程提供管理能力。

## 6. 目录匹配和输入粒度

### 6.1 匹配算法

关键词是字符串，不是待读取的目录，不做存在性检查、目录遍历或 glob/正则解释。

匹配时只做简单的规范化和包含判断：路径分隔符统一为 `/`，使用 `casefold()` 忽略大小写，多个关键词之间为「或」。列表元素必须为字符串；拒绝空白关键词，表达「全部」时使用 `[]`。

```python
def matches(cwd: str, keywords: list[str]) -> bool:
    directory = cwd.replace("\\", "/").casefold()
    return not keywords or any(
        keyword.replace("\\", "/").casefold() in directory
        for keyword in keywords
    )
```

这是行为示意，实施时只保留一个共享匹配函数，由 Codex 和 Claude Code 共用。

| 关键词 | 原始 cwd | 结果 |
| --- | --- | --- |
| `["workspace/ReMe"]` | `/Users/yuli/workspace/ReMe` | 匹配 |
| `["workspace/ReMe"]` | `/Users/yuli/workspace/ReMe2` | 匹配 |
| `["workspace/ReMe"]` | `/Users/yuli/workspace/ReMe3` | 匹配 |
| `["workspace/ReMe"]` | `/home/user/WORKSPACE/reme` | 匹配 |
| `["workspace/ReMe"]` | `C:\Users\user\workspace\ReMe2` | 匹配 |
| `["workspace/ReMe"]` | `/Users/yuli/workspace/QwenPaw` | 不匹配 |
| `[]` | 任意目录 | 不做目录过滤 |
| `["workspace/ReMe", "research/memory"]` | 包含其中任意一个关键词 | 匹配 |

`workspace/ReMe` 能匹配 ReMe2 和 ReMe3 是本次要求的包含语义，不改成目录前缀、目录相等或路径边界匹配。

### 6.2 必须使用来源的原始 cwd

匹配依据是 Codex/Claude Code 对话记录中的 `cwd`，不能用以下内容代替：

- ReMe 自己的工作区目录。
- `resource/codex_dialogue/...` 等存档路径。
- 对话正文里偶然提到的某个目录。
- 项目记忆目录 `project/reme/`。

从本地采集、上传到服务端或经过重试后，原始 cwd 的匹配含义保持一致，接收端不要求源机器的目录在本机存在。

对于有目录限制的原生事件，如果缺少可核对的原始 cwd，不把它当作匹配成功；以明确的永久拒绝报告输入信息不完整，不将相同错误输入无限重试。项目默认接入可按 cwd 筛选的对话分片；聚合 trace 不作为受限项目的直接输入。截图、手工事件、SSE 等其他来源按其显式接入配置进入候选，不要求它们伪造 Codex 的目录字段。

### 6.3 一个包中混有多个目录时怎么处理

当前一个资源包可能包含多个 cwd。只检查 `working_directories` 中是否有一个匹配，然后把整包交给项目，会把其他目录的对话也交给该项目。

建议在现有可读对话生成阶段按 cwd 形成独立 Markdown 分片和独立 Event。继续保留同一批次的一个资源包和同一份原始 trace，不按项目复制内容：

```text
resource/codex_dialogue/<date>/<batch>/
├── metadata.json
├── dialogue-<cwd-a-hash>.md              cwd A 的可读对话
├── dialogue-<cwd-b-hash>.md              cwd B 的可读对话
├── <referenced-images>                  仅保留已有图片引用机制
└── .delivery.json                       events 保存本包各分片的稳定 Event
```

每个分片内继续保留原有的会话、轮次、消息顺序和来源标识。每个 Event 只引用自己的 Markdown 和相关附件，并携带该分片的 cwd；`completed_turn_ids` 按分片正确计算。

沿用采集器的 Inbox 大小限制，在冻结资源包之前按各分片的实际文件名、原始 cwd、图片路径和问答轮次预估事件大小，超过限制就保留游标并拆到下一批；大小预估与实际发布共用分片命名和分组规则。

普通接收方接收全部分片，得到的信息内容不减少；项目接收方只接收匹配的分片。同一个 cwd 的分片可以被多个项目复用。

分片 Event ID 由资源包和分片身份稳定生成，重试时不重新生成身份。现有 `.delivery.json` 已能保存事件列表，复用其接收方确认和重试机制，不增加第二套项目投递日志。

实施时需要同步调整原来假设只有一个 `dialogue.md` 或一个 Event 的测试和资源说明。这里是输入格式的有意变更，不再维持两套重复的可读对话格式。

### 6.4 匹配发生在入队前

共享的 runtime 事件接收入口根据项目配置做筛选，覆盖本地投递和远程 `manage_connector action=send`，避免只在某一种采集器里生效。

不匹配是正常过滤结果：不进入项目 Inbox、不累计触发轮数，也不作为来源错误无限重试。真实的解析、文件读取或投递失败仍按现有错误路径处理。空过滤结果是一次正常完成的交接，Collector 可以结束本次投递。

路径匹配只减少候选输入。进入 runtime 后，Agent 再结合项目名称、已有描述和上下文判断信息是否真正属于项目。路径匹配不代表内容一定相关。

## 7. 每轮 Agent 的工作流程

```text
Codex / Claude Code / 其他已接入事件
                  |
         原生对话按 cwd 做目录匹配
                  |
             项目 Inbox
                  |
        读取 TASK.md 和 PROJECT.md
                  |
         阅读来源，判断内容相关性
          /                       \
       无关                         有关
        |                            |
   不修改业务文件              读取相关 Todo / Idea / 主题
        |                            |
        |                    更新项目描述、主题和已有进展
        |                            |
        |                    检查文件、结构及引用
        |                            |
        +----------> submit_summary <+
                   messages 可为空
                          |
               成功收据与事件确认
```

具体步骤如下：

1. 读取实际 `TASK.md`，确认本项目要求；读取 `PROJECT.md`，为空是正常状态。
2. 通过项目目录概览了解已有主题，查询相关 Todo 和 Idea，读取需要修改的完整进展。
3. 阅读本轮事件及其引用的材料，补读有关的截断内容，区分事实、推断、尝试和已验证结果。
4. 无关信息直接跳过；没有项目描述时，根据项目名和当前有依据的对话逐步建立描述，不要求用户先补简介。
5. 相关信息优先合并进已有内容，持续更新项目描述；必要时维护、合并或删除主题文档。
6. 已有 Todo 的进展可以自主更新；发现需要新增 Todo、Idea 或关闭 Todo 时，按 skill 要求提出有依据的建议并提醒用户。
7. 调用 `check_markdown`，修复结构和链接错误；JSONL 的结构和状态一致性由 Notebook 存储操作校验，结束检查时也应发现实际文件损坏。
8. 调用一次 `submit_summary`。有必要提醒时提交简短内容；否则传 `messages: ""`。
9. 继续使用现有运行结果、Inbox 收据和 Outbox 交接，不为了项目再写一份 daily。

来源读取失败、JSONL 损坏、链接错误等不能被解释为「没有项目相关信息」。处理失败时沿用当前失败和重试机制。

## 8. 记忆维护和管理 skill 的具体改动

### 8.1 新增 `project-memory`

文件：`reme/components/proactive/runtime/skills/project_memory.yaml`。

该文件沿用现有运行时资源格式，包含中英文 skill 字段，负责以下能力：

- 说明项目目录和文件职责，允许空 `PROJECT.md`。
- 按新增事件判断项目相关性，忽略无关内容。
- 阅读、完善 `PROJECT.md`，维护主题文档和相关链接。
- 参考 auto-dream 的证据、合并、纠错和遗忘原则，保持仍有效的信息。
- 明确长期记忆的共同内容标准：用 Markdown 结构化组织，简洁但完整，用大白话写清楚，具体要求见 8.5。
- 使用 `manage-notebook` 读取和更新结构化记录，不复制其完整参数手册。
- 要求新增 Todo、Idea、关闭 Todo 先交用户决策，把建议放在提醒中。
- 说明无关、无变化、普通进展和小修小改保持静默。
- 检查后调用 `submit_summary`，不提醒时显式传空。

主题文档沿用 auto-dream 的 YAML `name`、`description` 和相对链接规则。`PROJECT.md` 是项目描述，允许空文件和普通 Markdown，不强制写成 digest 主题格式。

### 8.2 修改 `manage-notebook`

文件：`reme/components/proactive/runtime/skills/manage_notebook.yaml`。

- 保留 Todo/Idea 的查询、创建、修改、进展维护、关闭、归档、恢复和关联说明。
- 更新存储位置说明：每项目的三个 JSONL 文件。
- 更新 `list_projects`：发现项目目录，空项目也可见。
- 说明项目绑定下省略项目参数时使用当前项目；普通调用沿用显式项目或现有「随笔」默认项目。
- 删除旧的后台专属允许字段说明，以及依赖 `proactive-record` 写 daily 提醒的段落。
- 参数说明保持在这里，项目每轮工作的顺序和提醒原则放在 `project-memory`。

不要求模型加载 `memory-dream` skill 才能维护项目，也不为项目 runtime 加载 `proactive-record`。项目自己的记忆文件和运行收据已经承担这两类职责。

### 8.3 修改 `manage-proactive-runtime`

文件：`reme/components/proactive/runtime/skills/manage_proactive_runtime.yaml`。

- 创建前先 list，读取已有同类 TASK.md 作为参考，调整后填写新任务要求。
- 给 create 增加 `project_name` 和 `path_keywords`，给 update 增加 `path_keywords`。
- 项目 Agent 按 `auto_project_{project_name}` 命名，示例与接收名单统一使用该约定。
- 明确项目使用 `agent_type=event`，绑定两个 skill 以及需要的 Job 工具。
- 替换旧 Notebook 事件跟进示例，增加完整的项目创建、来源接入、目录匹配修改和清空匹配条件示例。
- 说明创建时的 `task_description` 是 `TASK.md` 内容，项目描述不必填写。
- 说明静态预置的默认任务来自 `proactive.yaml` 的 `initial_task`。
- 创建后回读 runtime、来源接收名单，并核对是否真正收到新事件。
- 停止或删除项目任务时，沿用共享来源的接收方移除流程，保留项目文件。

### 8.4 修改 `manage-connector`

文件：`reme/components/proactive/runtime/skills/manage_connector.yaml`。

清理旧 `todo_follow_up` 示例，用项目 runtime 示例说明如何在保留其他接收方的情况下接入两路可读对话。说明 `path_keywords` 属于 runtime 设置；Connector 继续管理来源、输出和接收名单，不重复保存项目的匹配规则。

### 8.5 `memory-dream` 与 `project-memory` 的共同内容标准

两个 skill 都是持续维护对应范围的长期记忆，区别在维护对象：

- `memory-dream` 维护绑定类别的长期记忆，例如 Personal、Procedural 或 Wiki。
- `project-memory` 维护一个项目的长期记忆，包括逐步完善的项目描述、已确认决定、关键进展和主题知识，同时借助 Notebook 工具跟进 Todo 和 Idea。

两个 skill 都明确要求以下内容标准，直接写进各自的 skill：

| 要求 | 具体含义 |
| --- | --- |
| Markdown 格式 | 项目描述和主题记忆使用 `.md`。主题继续遵守现有 frontmatter 和链接约定；Todo、Done、Idea 保持 JSONL。 |
| 结构清楚 | 根据内容使用合适的标题、短段落、列表或表格。同一主题放在一起，让读者能找到结论、条件和依据；不强制每个文档套同一组章节。 |
| 简洁 | 合并重复信息，删掉空话和没有复用价值的过程叙述，不把聊天记录逐条搬进记忆，也不反复追加同一结论。 |
| 完整 | 保留理解和使用这条记忆所必需的背景、适用范围、关键条件、结论、必要步骤、验证结果及来源。时间、版本和失败边界在影响判断时保留，不能为了缩短而省掉。 |
| 大白话 | 使用直接、具体、容易理解的句子，先把事情说明白。必要术语保留，避免抽象口号、模糊评价和没有信息量的套话。 |
| 有依据 | 区分事实、推断、尝试和已验证结果，保留可回查的来源；不把未确认建议写成已经决定的要求。 |
| 持续整理 | 根据新证据修订已有内容、合并重复主题、清理失效内容，保持当前可用的描述；不是只追加、不回头整理。 |

「简洁但完整」指：以后重新阅读这份记忆时，能直接理解发生了什么、在什么条件下成立、依据是什么；需要复用方法时，关键步骤和验证结果也足够。不要求保留所有对话过程，也不把每个主题扩写成完整教程。

可以在两个 skill 中使用相同的核心要求：

> 持续维护当前范围内有用的长期记忆。用 Markdown 清楚组织内容，简洁但完整，使用大白话。合并重复信息，保留必要背景、适用条件、关键结论和原始依据；涉及方法时保留必要步骤及验证结果。根据新证据更新已有内容，不把对话流水账直接堆进文档。

digest 的正文链接、图片和来源元数据还必须拒绝引用配置的临时 `resource_dir`，即使文件当前存在也不能通过检查。两种语言的 memory-dream skill、三类默认任务和每轮任务提示都要说明：关键依据写进长期记忆正文，关联持久文件或原始公开网址。检查使用实际配置的资源目录，兼顾自定义目录、编码后的链接、HTML 引用和来源元数据；代码示例不视为实际引用。来源元数据支持合法的 Markdown 链接和普通相对路径，包括带空格的文件名，不把整段 Markdown 链接误当成文件路径。不把临时资源复制一遍伪装成已验证的长期引用。

因此，`reme/components/proactive/runtime/skills/memory_dream.yaml` 也列入后续修改范围：补充长期记忆定位和上述内容标准，保留原来的类别绑定、主题维护、检查和提醒流程。项目 skill 使用同样的内容标准，两者无需互相加载。

## 9. Notebook JSONL 存储和通用工具

### 9.1 存储语义

每行一个 UTF-8 JSON 对象，非空文件以换行符结束。每行代表一条记录的当前完整状态，不把重复追加多个版本当成状态更新。

尽量复用现有 Todo、Idea、TodoProgress 字段，保留 ID、项目、正文、状态、创建时间、关闭时间、进展、截止时间、关闭备注和 Idea 关联。避免为了这次重构另造一套同义业务模型。

| 文件 | 允许内容 | 状态约束 |
| --- | --- | --- |
| `todo.jsonl` | 尚未关闭的 Todo。 | `pending` 或 `in_progress`，无关闭时间。 |
| `done.jsonl` | 已关闭 Todo。 | `closed`，有关闭时间；完成或取消沿用关闭备注表达。 |
| `idea.jsonl` | 项目的全部 Idea。 | 使用现有关闭时间区分是否归档，不再增加 Idea 归档文件。 |

API 中继续返回 `project` 字段。若磁盘记录也保留该字段，需要校验它与所属目录一致。项目名使用共享校验，不能把旧的任意路径字符串直接拼成文件系统路径。

关闭 Todo 是保留 ID 的移动：从 `todo.jsonl` 移到 `done.jsonl`。重开反向移动，保留历史进展并沿用现有清除关闭信息的语义。

下面展示一条待办的文件表示。示例为一行一个完整对象；进展的来源可以继续记录在现有正文中，不为此强制增加一套来源字段。

```jsonl
{"id":"t001","project":"reme","text":"验证移动端连接恢复","status":"in_progress","progress":[{"time":"2026-12-07T10:00:00+08:00","text":"Android 验证通过，iOS 待验证。依据见 [连接测试](mobile_connection.md)。"}],"created_at":"2026-12-07T09:00:00+08:00"}
```

这条记录位于 `todo.jsonl`。用户确认关闭后，同一个 ID 连同进展移动到 `done.jsonl`，状态改为 `closed` 并写入关闭时间和备注。Idea 与 Todo 继续通过现有 `source_idea` 关联，不创建额外关系数据库。

### 9.2 写入和故障恢复

新增轻量的共享项目文件工具，供 runtime 初始化和 Notebook Step 使用，不增加长生命周期的项目管理 Component。

- 文件初始化使用仅缺失时创建。
- 写入前读取和校验当前源文件；非法 JSONL、重复 ID 和状态不一致不能当成空集合修复。
- 使用现有锁、文件版本检查和原子替换原语。
- Todo 关闭、重开以及现有跨项目移动涉及多文件时，沿用简洁的提交意图和恢复方式，内部记录放在 `metadata/project/`，不污染业务文档。
- 出现并发外部修改时报告冲突，重读后再处理，不覆盖未知变化。
- 不新增后台审批字段、批准令牌、模型操作序列号或通用业务幂等框架。

事务恢复保证同一提交不会发布一半；不把它宣传为所有模型新增建议都能自动语义去重。模型重试前仍按 skill 查询已有内容，重复事件继续由现有 Inbox 身份机制处理。

### 9.3 `manage_notebook` 的改动

保留现有统一 Job 和 Step，把底层存储换为项目文件：

- `list_projects` 从项目目录枚举，读取记录计数，空项目也返回。
- Todo 查询的 active、archive、all 分别对应 `todo.jsonl`、`done.jsonl`、二者合并。
- Idea 的范围根据 `idea.jsonl` 中的归档状态筛选。
- 查询、排序、分页、完整进展读取、进展匹配和 Idea 关联继续沿用现有业务含义。
- 项目 runtime 的调用默认使用绑定项目；工具结果返回真实记录和项目位置。
- Remy 或普通调用可以跨项目查询。按 ID 操作没有项目上下文时从项目源文件定位；遇到歧义明确报错。
- 现有调整条目项目的行为需要真正移动记录到目标项目目录，不能只改 JSON 的 `project` 值。
- 删除 `_automatic_notebook` 及依赖该标记的只读/只进展写入分支。

skill 要求先让用户决定新增和关闭，但工具不因为调用方是后台 runtime 就额外禁止这些操作。这是本次明确选择的简化边界。

### 9.4 新增 `list_project_memory`

作为内部 Base Job，由项目 runtime 绑定，模型不传文件系统目录。返回绑定项目的信息：

- 项目名、项目目录、`PROJECT.md` 路径和是否为空。
- 现有主题的路径、`name`、`description`，逐文件报告读取或格式问题。
- Todo、Done、Idea 文件路径，供 Agent 通过 Notebook 工具读取具体记录。

初始空 `PROJECT.md` 不报错；主题文件错误不能被省略成「没有主题」。目录列表直接从源文件生成，不新建一份需要同步的主题清单。

## 10. 检查、索引、搜索和提醒

### 10.1 复用检查器

在现有 `MarkdownRun` 中增加项目场景，供 `check_markdown` 和轮次结束检查共同使用：

- 绑定范围是当前项目目录。
- 允许空 `PROJECT.md`；非空时检查实际存在的相对链接，不要求固定章节或 digest frontmatter。
- 必需项目文件缺失时返回逐文件检查错误，仍允许 Agent 进入轮次修复；修复前不确认消费输入。
- 主题沿用 auto-dream 的结构和来源链接要求。
- 删除、合并和重命名主题后检查受影响引用。
- JSONL 结构及 Todo 文件归属的一致性复用项目存储校验，损坏时明确报错。
- 检查输出包含本轮项目文件变化，提醒可以引用相关项目文件。

`TASK.md` 不在项目记忆检查范围内。普通 auto-dream 和每日记录沿用已有检查规则，不因允许空项目描述而放宽 digest 的主题规则。轮次在确认消费输入之前重新校验当前文件，模型结束后的并发修改也必须通过检查。

### 10.2 索引与搜索

把 `project_dir` 下的 Markdown 加入现有文件索引和文件目录表的监听范围。无需新建一套向量库或项目专属索引服务。

- `PROJECT.md` 和主题文档可被普通工作区搜索发现。
- 项目 runtime 的 `search_workspace` 默认限定当前项目目录，范围在排序前应用。
- Todo、Done、Idea 通过 Notebook 工具按字段精确查询，不为了搜索便利把 JSONL 伪装成 Markdown。
- 新增、修改、删除项目文档后更新派生索引；可以从源文件重建。
- 项目文件变化只更新派生状态，不再次向项目 Inbox 投递自己的修改，避免自触发。
- 把 `project_dir` 加入记忆检索监听，不等于把项目文件自动加入旧 Dream 的所有输入来源。

### 10.3 提醒和静默

继续使用现有 `submit_summary`、Outbox、Remy Inbox 和通知处理流程。

```json
{"messages": ""}
```

表示本轮静默，不创建通知记录。仅最终回复写了「没有变化」不能代替 skill 要求的工具调用。轮次结束仍做已有结果检查和输入确认。

有提醒时写简短、能直接理解的内容：

- 需要用户决策时通常使用 P1。
- 有值得同步的实质变化时通常使用默认 P2。
- 只有明确需要立即处理时才使用 P0。
- 详细证据保存在项目描述、主题或待办进展中，不把提醒写成过程日志。

示例：来源说明某项测试已通过，Agent 可以更新待办进展，但建议关闭时先提醒「测试已经通过，是否关闭发布验证待办？」。用户同意后，Remy 调用相同 Notebook 工具关闭，再由后续对话完善项目描述。

不为提醒新增一个待审批数据库。没有新证据的重复建议不反复提醒，这是 skill 的行为要求，不额外增加复杂的语义提醒去重服务。

## 11. 源码改动目录树

标记：`[增]` 新增文件，`[改]` 修改文件，`[删]` 删除文件，`[复用]` 保持机制、验证联动。

目录树给出预期落点；实施中可以合并相邻的小工具，但不能丢失对应能力。共享测试文件只修改相关部分，不因出现旧名称而整份删除。

```text
ReMe2/
├── reme/
│   ├── schema/
│   │   ├── application_config.py              [改] project_dir、启动目录；删除 notebook_dir
│   │   ├── proactive_agent.py                 [改] 项目绑定、path_keywords、create/update 校验
│   │   ├── agent_view.py                      [改] runtime 项目信息、ClientInfo.project_dir
│   │   ├── notebook.py                        [改] 共享项目名校验、项目目录下的查询语义
│   │   ├── todo.py                            [复用/必要小改] 保留业务字段，校验新存储归属
│   │   ├── idea.py                            [复用/必要小改] Idea 在单文件内表达归档状态
│   │   ├── resource_metadata.py               [复用/必要小改] 分片 cwd、每文件轮次信息
│   │   ├── resource_delivery.py               [复用/必要小改] 包内多 Event 的确认与清理引用
│   │   ├── event.py                           [复用] metadata 携带原始 cwd，不另造项目事件模型
│   │   └── proactive_overview.py              [复用/必要小改] 继承项目状态和文件展示
│   ├── config/
│   │   ├── proactive.yaml                     [改] 删除旧预置；新增 auto_project_reme、initial_task、工具和参数
│   │   ├── collector.yaml                     [改] 两路可读对话接收方更新
│   │   ├── default.yaml                       [改] 项目 Markdown 纳入索引与目录监听
│   │   ├── proactive_cc.yaml                  [复用] 验证继承得到新项目配置
│   │   └── proactive_as.yaml                  [复用] 验证继承得到新项目配置
│   ├── components/proactive/
│   │   ├── manager/
│   │   │   ├── _registry.py                   [改] 保存项目字段、校验绑定、支持匹配条件更新
│   │   │   ├── local.py                       [改] 构造参数、项目初始化、入队前匹配
│   │   │   └── base.py                        [复用/必要小改] 正常过滤与投递交接结果一致
│   │   ├── connector/
│   │   │   ├── manager.py                     [改] 输出信息及项目接入流程核对，复用现有接口
│   │   │   ├── controls.py                    [复用] 保留来源完整接收名单和开关
│   │   │   └── collector_facts.py             [复用/必要小改] 多 Event 包的投递状态准确
│   │   ├── runtime/
│   │   │   ├── proactive.py                   [改] 项目配置、状态、初始化及项目工具上下文
│   │   │   ├── proactive.yaml                 [复用/必要小改] 通用角色提示支持项目工具
│   │   │   ├── base.py                        [复用/必要小改] 保持生命周期和会话绑定
│   │   │   ├── _skills.py                     [复用] 已自动发现 skills/*.yaml，无需手动注册新 skill
│   │   │   └── skills/
│   │   │       ├── project_memory.yaml        [增] 项目消化、描述/主题维护和提醒流程
│   │   │       ├── manage_notebook.yaml       [改] 新存储和通用操作；删除旧后台章节
│   │   │       ├── manage_proactive_runtime.yaml [改] 新参数、项目创建/更新/接入示例
│   │   │       ├── manage_connector.yaml      [改] 清理旧接收方示例
│   │   │       ├── memory_dream.yaml          [改] 明确长期记忆定位及共同写作标准，保留原流程
│   │   │       └── proactive_record.yaml      [复用] 其他任务继续使用，项目不加载
│   │   ├── inbox/                             [复用] 输入身份、批处理、锁和收据
│   │   └── outbox/                            [复用] 提醒准备、交接、重试和通知
│   ├── steps/
│   │   ├── common/app_config.py               [改] get_client_info 返回 project_dir
│   │   ├── proactive/
│   │   │   ├── base.py                        [改] 删除旧标记；识别项目工具上下文
│   │   │   ├── agent.py                       [改] 项目运行输入、项目检查及收尾
│   │   │   ├── agent.yaml                     [改] 解释项目工作目录和输入，不强制 daily
│   │   │   ├── overview.py                    [改] 展示项目文件和 runtime 绑定
│   │   │   ├── connector/
│   │   │   │   ├── base.py                    [改] 复用包内多 Event，携带正确来源元数据
│   │   │   │   └── harness/
│   │   │   │       ├── dialogue.py            [改] 按 cwd 生成可读分片及相关附件
│   │   │   │       ├── dialogue.yaml          [改] 分片描述、保留会话与消息来源
│   │   │   │       ├── _package.py            [改] 分片 metadata 和稳定 Event 身份
│   │   │   │       ├── base.py                [复用/必要小改] 保留采集游标和批次提交
│   │   │   │       ├── _dialogue_index.py     [复用] 采集一次，不为项目复制扫描器
│   │   │   │       ├── _codex_index.py        [复用] 使用已有原始 cwd 与消息身份
│   │   │   │       └── _claude_code_index.py  [复用] 使用已有原始 cwd 与消息身份
│   │   │   └── tools/
│   │   │       ├── _notebook_store.py         [删] 集中 JSON 数组和旧归档分片实现
│   │   │       ├── manage_notebook.py         [改] 改接项目 JSONL，删除后台专属限制
│   │   │       ├── list_project_memory.py     [增] 绑定项目目录概览
│   │   │       ├── manage_proactive_runtime.py [改] 传递和返回新参数
│   │   │       ├── check_markdown.py          [改] 复用活动轮次检查，支持项目场景
│   │   │       ├── submit_summary.py          [复用/必要小改] 空消息静默、项目变化路径
│   │   │       ├── list_digest_memory.py      [复用] auto-dream 原目录概览
│   │   │       └── __init__.py                [改] 注册新增 Step
│   │   └── index/search.py                    [改] 当前项目的搜索前置范围
│   └── utils/
│       ├── files/project_store.py             [增] 目录初始化、JSONL、项目发现和简单提交恢复
│       ├── files/workspace_files.py           [改] 复用文件原语，项目记录维持原有字节上限
│       ├── documents/markdown_validation.py   [改] 项目检查、空 PROJECT、主题和链接
│       └── proactive_overview.py              [改] 项目文件引用与状态投影
├── reme_studio/
│   ├── client/
│   │   ├── src/
│   │   │   ├── tasks.ts                       [改] 项目创建和匹配参数、设置比较与请求构造
│   │   │   ├── notebook.ts                    [改] 空项目发现、记录与项目参数校验
│   │   │   ├── wire.ts                        [生成更新] 跟随后端 schema，不手写第二份契约
│   │   │   ├── i18n.ts                        [改] 项目字段提示；删除旧 runtime 专属文案
│   │   │   ├── workspace.ts                  [复用/必要小改] 打开真实 PROJECT 和主题路径
│   │   │   └── connectors.ts                 [复用/必要小改] 项目创建后的来源接入调用
│   │   ├── scripts/client-contract.py         [复用/必要小改] 根据新 schema 生成客户端契约
│   │   └── tests/
│   │       ├── tasks.test.ts                  [改] 创建、更新、空匹配列表和参数传递
│   │       └── contract-fixture.ts            [生成更新] fixture 包含项目字段
│   └── workbench/
│       ├── src/
│       │   ├── tasks/
│       │   │   ├── editor.tsx                 [改] 项目绑定、接入流程和创建结果
│       │   │   ├── settings.tsx               [改] 路径关键词列表编辑与帮助文字
│       │   │   ├── settings-draft.ts          [改] 新字段回显、保留、清空和序列化
│       │   │   ├── runtime-label.ts           [改] 删除旧 todo_follow_up 映射
│       │   │   └── document.tsx               [复用] TASK 编辑仍用现有文件机制
│       │   ├── notebook/
│       │   │   ├── index.tsx                  [改] 空项目可见；按新存储结果刷新
│       │   │   ├── editor.tsx                 [改] 安全项目名、创建时项目归属
│       │   │   ├── detail.tsx                 [复用/必要小改] 关闭/重开/关联按新结果显示
│       │   │   └── list.tsx                   [复用] 列表仍使用统一 Notebook API
│       │   ├── proactive/
│       │   │   ├── status.tsx                 [改] 显示绑定项目和匹配条件
│       │   │   └── details.tsx                [改] 项目文件与输入处理状态
│       │   ├── desktop/notebook.tsx           [复用/必要小改] 使用共享 Notebook 工作区
│       │   └── mobile/notebook.tsx            [复用/必要小改] 使用共享 Notebook 工作区
│       └── tests/
│           ├── task-settings.test.ts          [改] 关键词列表的编辑、回显、清空
│           ├── proactive-fixtures.ts          [改] 用项目 runtime 替代旧预置
│           ├── proactive-flow.test.ts         [改] 输入、项目文件和状态展示
│           └── proactive-details.test.ts      [改] 项目字段与真实文件引用
├── deploy/
│   ├── huggingface/reme.yaml                  [改] 默认项目 runtime 的托管覆盖名称
│   └── modelscope/reme.yaml                   [改] 默认项目 runtime 的托管覆盖名称
├── tests/unit/
│   ├── test_proactive_notebook.py             [删] 旧后台受限写入场景
│   ├── test_project_memory.py                 [增] 项目轮次、空描述、更新与静默提醒
│   ├── test_project_store.py                  [增] 文件布局、JSONL、移动和冲突恢复
│   ├── test_project_routing.py                [增] cwd 分片、关键词匹配和正常过滤
│   ├── test_notebook.py                       [改] 通用 CRUD 改测项目 JSONL
│   ├── test_application_config.py             [改] project_dir 与启动目录
│   ├── test_client_info.py                    [改] project_dir 返回契约
│   ├── test_manage_proactive_runtime.py        [改] 项目参数、修改和恢复
│   ├── test_proactive_runtime.py              [改] 项目绑定、初始化、删除旧标记断言
│   ├── test_proactive_agent.py                [改] 项目 skill、检查和工具收尾
│   ├── test_agent_skills.py                   [改] 新 skill 发现、生成和清理
│   ├── test_markdown_validation.py            [改] 空 PROJECT 合法，digest 规则保持
│   ├── test_search_step.py                    [改] 当前项目搜索范围
│   ├── test_file_catalog.py                   [改] 项目 Markdown 可发现且可重建
│   ├── test_codex_dialogue.py                 [改] 多 cwd 分片和新接收方
│   ├── test_claude_code_dialogue.py            [改] 同上，共用匹配语义
│   ├── test_connector_outputs.py              [改] 接收方修改、多 Event 包的确认
│   ├── test_remote_connector.py               [改] 远程原始 cwd 和筛选后的确认
│   ├── test_manage_connector.py               [改] 完整接收名单合并与接入回读
│   ├── test_proactive_overview.py             [改] 项目字段和项目文件展示
│   └── proactive_helpers.py                   [改] 新项目 runtime 测试夹具
└── docs/
    ├── plans/project-proactive-runtime.md      [新增] 中文设计与完整实施清单
    ├── zh/
    │   ├── services.md                        [后续改] 新项目工作区、Notebook 工具；删旧限制
    │   ├── configuration.md                   [后续改] 新参数、默认 auto_project_reme 和匹配说明
    │   ├── proactive_runtime.md               [后续改] 项目创建、接入和生命周期
    │   ├── auto_resource.md                   [后续改] cwd 分片、原始来源和接收方
    │   ├── memory_as_file.md                  [后续改] 项目与 daily/digest 的目录关系
    │   └── memory_search.md                   [后续改] 项目检索范围和结构化记录查询
    └── en/{services,configuration,proactive_runtime,auto_resource}.md
                                               [后续清理] 删除旧逻辑陈述和旧名称引用
```

设计文档只提供中文；现有中英文使用说明和运行时 Skill 随源码更新为新方案，清除旧 Notebook 专属说明。

`github-pages/.generated/`、`github-pages/dist/`、Studio 的生成发行目录和实际用户工作区不提交。生成站点当前排除了 `docs/plans/`；本方案不需要新增公开站点导航。

## 12. Studio 的必要调整范围

Studio 的改动围绕已有任务管理和 Notebook 页面，不新建一套项目应用或大规模改版。

### 12.1 任务创建与设置

- 普通任务创建流程继续可用；事件任务可选择绑定项目。
- 项目名与 runtime 名分别传递，避免把显示名称和存储目录混在一起。
- 路径关键词是可为空的字符串列表。采用每行一项，编辑时保留换行和输入原文，保存时去除空白行和每项两端空格；清空表示全部候选输入。
- 明确提示「工作目录包含任一关键词时匹配，忽略大小写」。
- 不增加项目简介必填输入。已有任务要求编辑器继续编辑 `TASK.md`。
- 创建项目时显式绑定两个 skill 和所需 Job 工具，不能继续使用普通任务默认的 `proactive-record`。
- 任务设置回显并保存 `path_keywords`，避免编辑其他设置时丢失匹配条件。
- 新选项目时默认按 20 轮、6 小时批处理；用户可以关闭批处理、改成普通事件冷却，保存时保留选择。
- 创建成功但来源接入失败时，分别显示结果并允许补接入。

### 12.2 Notebook 与文件查看

- 已创建、尚无 Todo/Idea 的项目出现在项目列表中。
- 活跃和关闭 Todo 的现有入口继续使用，底层分别来自 todo/done 文件。
- 通过已有工作区文件查看能力打开 `PROJECT.md` 和主题，不新增专用的项目 Markdown 编辑器。
- 不要求用户手工维护主题索引 JSON；项目描述中的链接和目录源文件即可表达大纲。

Desktop、Web、Android、iOS 共享客户端与 Workbench 的相关逻辑。本次没有新增移动端原生权限或原生服务的需求，计划不修改 Android/iOS 原生工程。发布新界面时仍需正常构建相应客户端，不能把共享前端源码变化说成旧安装包已自动更新。

## 13. 旧实现删除清单

### 13.1 整个文件删除

- `reme/steps/proactive/tools/_notebook_store.py`：由新项目存储替代。
- `tests/unit/test_proactive_notebook.py`：旧后台限制协议由新项目行为测试替代。

### 13.2 从共享文件中删除的内容

- `todo_follow_up` 预置及其 runtime 列表项。
- collector 和 skill 示例中的旧接收方名称。
- `_automatic_notebook` 的配置注入、上下文排除项、权限检查和测试断言。
- `notebook_dir` 及旧集中目录读写。
- `ARCHIVE_LIMIT`、旧 JSON 数组与编号归档分片代码。
- Notebook skill 里依赖旧 daily 提醒模式的后台跟进说明。
- Studio 的旧 runtime 标签及其专属翻译键。
- 文档中的旧存储布局、旧后台写入限制、旧任务创建示例。

### 13.3 继续保留的能力

通用 `manage_notebook` Job、Todo/Idea 业务模型、`manage-notebook` skill、Notebook 界面、统一 proactive 执行 Job、其他 runtime、auto-dream 和现有通知通道都继续存在。它们要么改接新存储，要么保持原行为，不因删除旧 Notebook proactive 而整片移除。

不新增旧名称别名、旧格式读取、启动扫描转换、旧新双写或历史数据迁移脚本。

## 14. 实施顺序与完成标准

### 第一步：配置、项目目录和存储

完成 `project_dir`、共享项目名校验、项目初始化和三个 JSONL 文件的读写。把 Notebook 工具改接新存储，删除旧 Store 和后台权限标记。

完成标准：空项目可创建并列出；通用 Todo/Idea 操作、关闭和重开在新文件中工作；已有用户文件不会被初始化覆盖。

### 第二步：项目绑定和事件筛选

贯通 Pydantic、静态配置、动态创建、注册持久化、状态与客户端字段；完成按 cwd 的可读输入分片和共享入队筛选。

完成标准：同一批中两个目录的内容能被分别投递；大小写、Windows 分隔符、ReMe2/ReMe3 包含匹配及空关键词列表符合约定；不匹配不会卡住投递重试。

### 第三步：项目 Agent 与工具

新增 `project-memory`、`list_project_memory` 和项目检查场景，改造两个管理 skill 和 Notebook skill。加入项目的搜索范围和文档监听。

完成标准：不要求初始项目描述；相关输入能更新描述、主题和已有进展；无关输入不改业务文件；空 `messages` 不产生通知。

两个记忆维护 skill 同时明确 Markdown 结构清楚、简洁但完整、使用大白话的内容要求。文档质量通过实际内容检查和模型运行评估，不把 Markdown 语法检查等同于内容质量验证。

### 第四步：预置和 Studio

在 `proactive.yaml` 配置 `auto_project_reme` 和默认 `initial_task`，绑定项目 `reme`，更新两路来源接收名单。Studio 传递项目参数、展示匹配条件和空项目，动态创建流程完成显式来源接入。

完成标准：新工作区可以直接得到默认 reme 项目；动态项目创建后能核对输入接入；调整其他设置不丢项目字段。

### 第五步：旧内容清理与完整验证

替换共享测试中的旧夹具，清理所有旧协议引用，更新中文说明，并清除现有英文说明中的旧逻辑。执行相应检查，记录真实测试范围。

完成标准：运行时代码没有旧 Notebook proactive 分支；保留原有无关能力；提交只含必要源文件、测试和文档，不包含用户工作区和生成产物。

## 15. 验证清单

本节列出源码验收和检查范围。自动化验证使用隔离工作区，不操作实际用户数据。

### 15.1 项目目录与 JSONL

- 应用启动创建 `project_dir`；自定义目录仍限定在 workspace 内。
- 新项目只有四个空业务文件，重复初始化不覆盖已有文件。
- 空项目出现在 `list_projects`；只有主题、没有记录的项目也可见。
- Todo 和 Idea 的创建、查询、排序、分页、进展修改和关联有效。
- 关闭与重开保持 ID 和进展，文件归属正确。
- Idea 归档不创建额外业务文件。
- 非法 JSONL、重复 ID、文件状态冲突和外部修改得到明确错误。
- 跨文件提交中断可以恢复，恢复冲突不会覆盖用户新修改。

### 15.2 Runtime 与来源

- create、status、list、update、delete、restore 正确传递项目字段。
- 只有项目绑定时使用项目工作区，普通任务按原机制运行。
- 项目名、空列表、字符串类型和重复项目绑定校验有效。
- 目录匹配在本地和远程入口一致，原始 cwd 不被接收端存档路径替代。
- 多 cwd 包拆分后，相关 Markdown、图片、轮次身份和 Event ID 正确。
- 正常过滤得到成功交接；真实投递失败继续重试。
- 两个项目可以复用同一份输入，互不消费对方 Inbox。
- 动态接入保持已有接收名单，不改原始 trace 输出。
- 来源停用时不被创建项目流程擅自启用。

### 15.3 Agent、检查和提醒

- 每轮读取实际 `TASK.md`，不是重新覆盖 YAML 模板。
- 空 `PROJECT.md` 合法，可以从有关输入开始完善。
- 无关输入不产生项目内容或提醒。
- 项目主题的新增、合并、删除、链接修复及来源保留符合 skill。
- 已有 Todo 进展可更新，新增和关闭的决策规则在 skill 中明确。
- 工具不再含 `_automatic_notebook` 后台禁止分支，不编写与用户简化要求相反的测试。
- `submit_summary(messages="")` 不创建 Outbox 通知；有提醒时沿用现有通道。
- 项目输出校验不会把 empty PROJECT 规则传播到 digest 主题。
- mock 测试验证流程、文件和工具调用；真实模型运行另行验证信息质量与提醒判断，不混为一谈。

### 15.4 搜索与界面

- 项目 Markdown 可被索引、更新和删除，派生状态可从文件重建。
- 项目搜索范围在排序前生效，不混入其他项目的记忆结果。
- 修改项目文档不会自触发无限运行。
- 客户端生成类型与后端 schema 一致。
- 关键词列表能回显、修改、清空；修改其他设置不丢字段。
- 桌面与移动布局均能显示空项目和绑定信息。

### 15.5 建议执行的检查

按实施步骤先运行相关 unit 文件，再按风险扩大范围。新增测试文件完成后可使用：

```bash
pytest tests/unit/test_project_store.py tests/unit/test_project_routing.py tests/unit/test_project_memory.py -v
pytest tests/unit/test_notebook.py tests/unit/test_manage_proactive_runtime.py tests/unit/test_proactive_runtime.py -v
pytest tests/unit/test_codex_dialogue.py tests/unit/test_claude_code_dialogue.py tests/unit/test_remote_connector.py -v
pytest tests/unit/test_markdown_validation.py tests/unit/test_search_step.py tests/unit/test_application_config.py -v
pre-commit run --all-files
```

从 `reme_studio/` 使用项目要求的 Node 版本执行：

```bash
npm run format:check
npm run typecheck
npm test
```

从 `github-pages/` 验证说明和站点生成：

```bash
npm test
npm run build
```

用隔离工作区验证新建、接入和运行；需要真实模型或实际服务切换时再明确环境。不能在单元测试中指向个人工作区或重建、清空用户记忆。

## 16. 方案范围与工作区生效边界

本文已经把最终范围整理为：两个新增 runtime 参数、一套项目源文件、一个新维护 skill、现有 Notebook 工具改造、显式来源接入和现有检查/提醒机制复用。

项目文件初始化发生在新版本服务启动或创建项目 runtime 时。源码开发不直接创建个人工作区中的项目文件、不退役正在运行的旧任务，也不迁移旧 Notebook 数据。实际切换沿用现有任务与来源管理流程。实现调整应同步修订本方案，不能重新引入已去掉的项目简介必填、待确认事项文件和审批状态机。
