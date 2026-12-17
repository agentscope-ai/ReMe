# Code · Context Layer 代码变更

[变更目录树](#code-tree) · [会话与概览](#session-overview) · [上下文索引](#context-index) · [Step 目录](#step-layout) · [从功能找到代码](#feature-map) · [已有实现与改动](#connector-reference) · [运行时数据目录](./workspace.md)

<a id="code-tree"></a>

## `reme/` 变更目录树

只列出[三条预置流程](./overall.md#presets)涉及的新增、调整和迁移。直接复用的代码见[已有实现与改动](#connector-reference)。

```text
reme/
├── builtin/
│   ├── config/
│   │   ├── file_system.yaml          # [已迁移] 基础文件操作、检索和索引维护
│   │   ├── default.yaml              # [已调整] 继承 file_system，配置项目映射、三条流程和授权
│   │   ├── connector.yaml            # [已调整] 继承 file_system，仅配置可选截图
│   │   └── studio.yaml               # [已调整] 继承 default，复用模型并提供编辑器和聊天
│   └── skills/
│       ├── index-skill/SKILL.md      # [已新增] 维护标签与文档链接
│       ├── index-skill_zh/SKILL.md   # [已新增] 中文版
│       ├── record-skill/SKILL.md     # [已新增] 编写概览和详情
│       ├── record-skill_zh/SKILL.md  # [已新增] 中文版
│       ├── reme/SKILL.md             # [已调整] 英文文件头更新示例
│       ├── reme_zh/SKILL.md          # [已调整] 中文文件头更新示例
│       ├── reminder_skill/SKILL.md   # [已新增] 判断提醒时机和优先级
│       └── reminder_skill_zh/SKILL.md # [已新增] 中文版
├── components/
│   ├── agent/
│   │   ├── agent_wrapper/
│   │   │   ├── base.py               # [已调整] 按应用语言加载通用技能，按任务绑定私有收件工具
│   │   │   ├── base.yaml             # [已调整] 删除动态技能目录模板
│   │   │   ├── claude_code/wrapper.py # [已调整] 保留原生技能隔离
│   │   │   └── codex/wrapper.py      # [已调整] 删除工作区技能目录注入
│   │   └── codex_app_server/
│   │       ├── base.py               # [已调整] 移除技能目录参数
│   │       └── sdk.py                # [已调整] 同步会话接口
│   ├── connector/
│   │   ├── base.py                   # [已调整] BaseConnector、FetchRequest、Page
│   │   ├── snapshot.py               # [已调整] 截图并按显示器去重
│   │   └── harness/
│   │       ├── base.py               # [已调整] 按会话保存消息和进度，按开关分配完整轮次
│   │       ├── claude_code.py        # [已调整] 解析 Claude Code 轮次、附件和工作目录
│   │       ├── codex.py              # [已调整] 解析 Codex 轮次、附件和工作目录
│   │       ├── journal.py            # [已新增] 按文件恢复进度、保存原文、投递后提交游标
│   │       └── sessions.py           # [已新增] 读取会话活动、原文代次和各轮工作目录
│   ├── context_agent/
│   │   ├── __init__.py               # [已新增] 注册项目 Agent
│   │   ├── base.py                   # [已新增] 按实例准备批次和目标文件，执行并确认
│   │   ├── base.yaml                 # [已新增] 三种预置任务、空主题模板和每批执行说明
│   │   ├── control.py                # [已新增] 保存 enabled，关闭时取消当前任务
│   │   ├── overviews.py              # [已新增] 校验概览路径和来源身份，合并会话工作目录
│   │   └── project.py                # [已新增] 匹配工作目录，复核归属并确定项目入口
│   ├── file_system/
│   │   ├── base.py                   # [已调整] 准备会话与主题的根目录
│   │   └── records.py                # [已新增] 复用受限读写、条件创建和版本冲突重试
│   ├── inbox/
│   │   ├── __init__.py               # [已新增] 注册三种收件箱
│   │   ├── base.py                   # [已新增] BaseInbox，身份、权限与持久化
│   │   ├── batch.py                  # [已新增] BatchInbox，批次领取、读取和确认
│   │   ├── harness.py                # [已新增] HarnessInbox，按 group_by 选取完整轮次，保留各来源进度
│   │   ├── message.py                # [已新增] MessageInbox，普通消息
│   │   └── reme_inbox.py             # [已新增] ReMeInbox，提醒、作废与接收方已读
│   ├── index/
│   │   ├── context/
│   │   │   ├── __init__.py           # [已新增] 注册 context_index
│   │   │   ├── base.py               # [已新增] BaseContextIndex，定义查询和索引维护接口
│   │   │   └── local.py              # [已新增] 主键、倒排、时间排序、分组、分页与快照
│   │   ├── markdown.py               # [已调整] 严格校验可编辑文件头，保留正文
│   │   ├── tag/local.py              # [已调整] 保护来源字段
│   │   └── __init__.py               # [已调整] 加载 context 索引包
│   └── __init__.py                   # [已调整] 加载 context_agent 和 inbox 包
├── core/
│   ├── dependencies.py               # [已调整] Ref 按已授权的实例名查找组件
│   └── job_scope.py                  # [已调整] 限定任务内的私有工具
├── enumeration/
│   └── component_enum.py             # [已调整] 增加 context_agent、context_index 和 inbox
├── jobs/
│   └── background.py                 # [已调整] 区分 Watcher 正常停止和调用方取消
├── schema/
│   ├── application_config.py         # [已调整] 增加 auto_memory_dir 和 dream_global_dir，校验路径
│   ├── context.py                    # [已新增] 会话身份、消息、项目归属和证据引用
│   └── notice.py                     # [已新增] 提醒、收件人与回执
├── utils/prompt.py                   # [已调整] Agent 共用语言选择、模板继承和内置技能加载逻辑
└── steps/
    ├── connector/
    │   ├── __init__.py               # [已新增] 加载采集、监听和资源清理 Step
    │   ├── collection.py             # [已迁移] 将快讯交给 MessageInbox，截图交给 ReMeFS
    │   ├── harness_watch.py          # [已新增] HarnessWatchStep，采集会话并投递完整轮次
    │   └── cleanup_resource.py       # [已新增] 按保留策略清理 Watcher 的原文和附件副本
    ├── context/
    │   ├── __init__.py               # [已新增] 注册会话和项目工具
    │   ├── list_context.py           # [已新增] 校验列表参数，绑定 context_index 和查询权限
    │   └── list_projects.py         # [已新增] 按权限列出当前配置的项目路径
    ├── context_agent/
    │   ├── __init__.py               # [已新增] 注册管理与执行 Step
    │   ├── manage.py                 # [已新增] manage_agent，校验管理权限与目标实例
    │   └── run.py                    # [已新增] RunContextAgentStep，核对准备结果，执行并确认
    ├── file_system/
    │   ├── __init__.py               # [已调整] 加载 update_frontmatter
    │   ├── _base.py                  # [已调整] 取配置、调用方和当前任务的权限交集
    │   ├── execution.py              # [已调整] 限定 Shell 可读原文并检查截断
    │   └── update_frontmatter.py     # [已新增] 校验 key、value 和版本，按权限更新文件头
    ├── inbox/
    │   ├── __init__.py               # [已新增] 注册收件和提醒工具
    │   ├── manage_reminder.py        # [已新增] 校验提醒发起方与接收方的权限
    │   └── read_inbox.py             # [已新增] 读取固定批次，为 items 中的每项生成读取提示
    ├── index/
    │   └── maintenance.py            # [已调整] 支持刷新和校验 context_index
    └── __init__.py                   # [已调整] 加载各功能的 Step 包
```

<a id="session-overview"></a>

## 谁读会话，谁写概览

沿用[会话 `abc`](./overall.md#session-project) 的例子。用户先在 `/work/ReMe2` 工作，切到 `/work/Axon2`，再切到 `/work/ReMe3`。

1. **读会话。** [Watcher](./harness_watch.md#messages) 保存原文和活动记录。`components/connector/harness/sessions.py` 提供读取函数，按授权范围核对原文代次、读取每轮的 `working_directory` 和会话活动时间。
2. **写概览。** [准备阶段](./agent.md#prepare) 通过 Auto Memory 调用 `components/context_agent/overviews.py`，核对 `OVERVIEW.md` 的路径和会话身份，合并出 `working_directories: [/work/ReMe2, /work/Axon2, /work/ReMe3]`。按原文代次合并本批行号到 `source_ranges`，并通过 FileSystem 按版本写回文件头。
3. **查项目。** `context_index` 复用相同的读取和校验函数，把三个目录交给 [project_context_agent](./config.md#projects)，得到 `project_names: [reme, axon]`。两个 ReMe 目录只计一次，项目名不写回会话文件。

`sessions.py` 和 `overviews.py` 都是普通函数模块，无需注册或在 YAML 中配置。回查历史引用时，Shell Step 先核对原文路径权限，再在 `context.resources` 锁内校验 `expected_generation` 和原文版本并执行读取。代次校验只在内部读取对应的私有记录。

<a id="context-index"></a>

## 上下文索引怎么工作

[`context_index`](../../reme/components/index/context/local.py) 位于 `reme/components/index/context/`，与 `keyword_index`、`tag_index`、`file_graph` 平级。它只回答「有哪些可见概览、哪个会话最近活跃」，不保存对话正文。查询示例见 [list_context](./tool.md#list-context)。

| 第一层 | 唯一键 | 列表顺序 |
| --- | --- | --- |
| `global` | 固定键 `global` | 根目录的全局记录，最多一条 |
| `project` | `project_name` | 项目名升序，多工作区共用一条 |
| `session` | `(harness, session_id)` | `last_active_at` 降序，时间未知放最后，同时间按会话键升序 |

主表的 `description` 取自[入口文件](./workspace.md#targets)的文件头，`origin_path` 从实际路径生成，同时记录文件版本。会话另记 `last_active_at`，优先取最近可信 Harness 活动时间，缺失时取最近消息时间。标签变动、文件写入和重建都不算会话活动。

### 怎样按工作目录关联项目

1. **收集目录。** 读取 [Auto Memory 文件头](./context_agent/auto_memory.md#output) 的 `working_directories`。尚未写进入口的目录可从 Watcher 已完成的轮次补充，按出现顺序去重。目录未知时跳过，不从对话正文推断。
2. **匹配项目。** 用 `bind()` 绑定 [project_context_agent](../../reme/components/context_agent/project.py)，调用 `project_names(working_directories)`。按目录顺序将首次命中的项目名加入 `project_names`，并将会话键加入对应的 `by_project` 集合。两者都可重建，项目名不写回会话文件，也不依赖项目概览是否已生成。
3. **保留依据。** 原文过期后，仍可用文件头的目录列表和[项目 Agent 当前加载的映射](./config.md#projects)重建整段会话的项目关联。任一目录命中即可列出整段会话，多个目录命中只计一次。

### 怎样查到最近的会话

以下沿用[工作区里的三个会话](./workspace.md#remefs)。用 1、2、3 简写完整会话键。假设最近活动依次为 `abc`、`xyz`、`def`。项目归属取[五轮对话](./agent.md#project-filter)的工作目录。

```text
1 = codex/abc
2 = claude_code/def
3 = claude_code/xyz

by_harness      codex → {1}             claude_code → {2, 3}
by_session_id   abc → {1}               def → {2}      xyz → {3}
by_project      reme → {1, 2}           axon → {1}
按活动时间排序   [1, 3, 2]
```

1. **定位。** 同时给出 `harness` 和 `session_id` 时按主键查。多条件取交集，例如 `harness="claude_code"` 与 `project_name="reme"` 只命中 `{2}`。会话 1 有两个目录命中 `reme`，在该项目内只计一次。
2. **判断会话是否可见。** 可以直接查看会话入口，或任一关联项目可见，就返回整段会话的摘要、入口、全部目录和项目名。项目筛选只决定选中哪些会话。返回前复核来源版本。
3. **排序和分页。** 对匹配的候选复用已计算的项目归属。每个会话按整段会话的最近活动时间排序。`group_by="harness"` 按 Harness 合并结果，统计各组会话数，按组内最新活动时间降序。最后计算总数，跳过 `(page - 1) × limit` 项，取至多 `limit` 项。一次查询使用同一版索引，跨页重新查询。

### 怎样更新和重建

- **入口变更。** 复用 [BaseIndex](../../reme/components/index/base.py) 的变更订阅，仅接收配置路径下符合入口规则的 `OVERVIEW.md`。增量更新只对变更的会话重新匹配项目并更新查询表，删除或移动时移除旧路径。仍有可信会话来源且获准查看，但摘要尚未生成时，列表显示「待整理」。
- **活动和项目变更。** 索引通过 `bind()` 绑定 FileSystem 和 `project_context_agent`。Watcher 提交[会话活动和轮次信息](./harness_watch.md#messages)后，通知索引受影响的会话，唤醒 `index.changes`。仅有活动变化也要更新排序。重启或替换项目 Agent 后，按新配置重算 `project_names` 和 `by_project`，保留仍由其他路径命中的关联。原文过期只移除失去全部依据的关联。
- **维护。** [维护 Step](../../reme/steps/index/maintenance.py) 通过 `Ref` 选择四种索引之一，接入 [refresh_indexes 和 reconcile_indexes](./config.md#config)。前者合并增量。后者核对入口文件、Watcher 私有记录和[项目 Agent 当前加载的映射](./config.md#projects)，补回遗漏的变更。
- **快照。** 用 [SnapshotStore](../../reme/components/index/snapshot.py) 将同一版数据原子发布到[私有目录](./workspace.md#local)。启动时恢复主表和查询结构。快照丢失或损坏时从工作区重建，无有效版本时返回 `index_rebuilding`，避免误报空列表。

<a id="step-layout"></a>

## Step 按功能分目录

`reme/steps/` 根目录只保留 [`__init__.py`](../../reme/steps/__init__.py) 和公共基类 [`base_step.py`](../../reme/steps/base_step.py)。具体 Step 放进对应的功能包。根目录加载各包，各包的 `__init__.py` 导入实现，内置 Step 在 `R.freeze()` 前完成注册。

[连接器](../../reme/steps/connector/collection.py)和[语音](../../reme/steps/speech/audio.py)已迁入各自的功能包，原有 `backend` 注册名保持不变。上方目录树只展开 Context Layer 涉及的改动。

### 从 Job 找到采集和清理代码

| 配置中的 Job | Step 注册名 | `steps/connector/` 下的文件 | 作用 |
| --- | --- | --- | --- |
| `capture_screen` | `collect_connector_step` | `collection.py` | [独立截图](../../reme/builtin/config/connector.yaml)，默认关闭 |
| `collect_finance_cls`、`collect_finance_btc` | `collect_connector_step` | `collection.py` | [金融插件](./plugin.md#finance)通过 `fetch()` 获取一批消息，和最新游标一起保存 |
| `watch_codex`、`watch_claude` | `harness_watch_step` | `harness_watch.py` | 保存会话原文，向已启用的 Inbox 投递行号 |
| `reconcile_indexes` 的定时阶段 | `cleanup_resource_step` | `cleanup_resource.py` | 索引校验后按[保留规则](./harness_watch.md#retention)清理 Watcher 的原文和附件副本 |

会话监听和原文清理的配置见 [default.yaml](../../reme/builtin/config/default.yaml)。

<a id="feature-map"></a>

## 从功能找到代码

[ReMe Core 工具](./tool.md#reme-core)复用 `steps/file_system/` 和 `steps/index/`。[Context Layer 工具](./tool.md#context-layer)放在 `steps/context/`、`steps/context_agent/` 和 `steps/inbox/`。

| 入口 | Step 实现位置 | 组件与数据 |
| --- | --- | --- |
| [采集、监听与清理](#step-layout) | `steps/connector/` | `components/connector/harness/` 解析对话，FileSystem 按授权读写原文和附件 |
| [`list_context`](./tool.md#list-context) | `steps/context/list_context.py` | `list_context_step` 用 `Ref` 绑定 `context_index`。索引按查询权限筛选、分组和分页，正文按需用 `shell` 读取 |
| `refresh_indexes`、`reconcile_indexes` | `steps/index/maintenance.py` | [`context_index`](#context-index) 与关键词、标签、文件图分别刷新和校验，每个 Step 只选一个索引 |
| [`list_projects`](./tool.md#list-projects) | `steps/context/list_projects.py` | 用 `Ref` 绑定 `project_context_agent`，只读列出有权查看的[项目路径](./config.md#projects) |
| `manage_agent` | `steps/context_agent/manage.py` | 按权限选择 `context_agent` 实例。`components/context_agent/control.py` 管理收件和执行开关，Watcher 与运行时共用 |
| [三条预置流程](./overall.md#presets) | `steps/context_agent/run.py` | `run_context_agent_step` 调用 `ContextAgent.run()`，领取输入、[准备入口](./agent.md#prepare)、调用模型并确认 |
| [`read_inbox`](./tool.md#read-inbox) | `steps/inbox/read_inbox.py` | 读取本次任务已领取的输入 |
| [`manage_reminder`](./tool.md#manage-reminder) | `steps/inbox/manage_reminder.py` | 按角色和授权处理个人提醒 |
| `shell`、`python` | [`steps/file_system/execution.py`](../../reme/steps/file_system/execution.py) | 在授权范围内执行 Shell 或沙箱 Python |
| `apply_patch`、`view_image` | [`steps/file_system/operations.py`](../../reme/steps/file_system/operations.py) | 应用文件补丁或读取图片 |
| `list_tags` | [`steps/index/list_tags.py`](../../reme/steps/index/list_tags.py) | 从标签索引分页列出可见标签 |
| `traverse` | [`steps/index/traverse.py`](../../reme/steps/index/traverse.py) | 沿文件图查询引用关系 |
| [`update_frontmatter`](./tool.md#update-frontmatter) | `steps/file_system/update_frontmatter.py` | 通用 Markdown 字段更新，复用 FileSystem 的条件写入和现有索引 |
| [`search`](./tool.md#search) | `steps/index/search.py` | 复用 `components/index/keyword/` 和 `components/index/tag/` 检索 Markdown 记录。用 [`shell`](./tool.md#shell) 查原始 JSONL |

AgentWrapper 和 Context Agent 共用 [PromptHandler.load_skill](../../reme/utils/prompt.py)，按应用语言从 `builtin/skills/` 加载[内置技能](./skill.md)。AgentWrapper 加入通用工具说明，Context Agent 按[配置](./config.md#config)把任务技能正文放入 Query。

<a id="connector-reference"></a>

## 已有实现与改动

用户请求走 `HTTP / MCP / CLI → Job → Step → Component`。Step 通过 `Ref` 选择组件，组件通过 `bind()` 声明依赖。新增内置能力在 `R.freeze()` 前注册。截图和快讯共用 `BaseConnector.fetch()`。Harness 用 Rust Watcher 逐文件恢复读取位置。

| 入口 | 实际行为 |
| --- | --- |
| [file_system.yaml](../../reme/builtin/config/file_system.yaml) | 文件操作、检索和索引维护。无 Watcher 或模型调用 |
| [connector.yaml](../../reme/builtin/config/connector.yaml) | [截图](../../reme/components/connector/snapshot.py)只保存变动的 PNG 和各屏最新摘要，不创建采集流水 |
| [default.yaml](../../reme/builtin/config/default.yaml) | [Journal](../../reme/components/connector/harness/journal.py) 按会话保存原文、活动和游标。各 [Inbox](./inbox.md#storage) 各自记录投递和处理进度 |
| [studio.yaml](../../reme/builtin/config/studio.yaml) | 在默认流程之上启用 Web、聊天与编辑器 |
| [ContextAgent](../../reme/components/context_agent/base.py) | 读取 `remefs://agents/{name}/TASK.md`，附上已加载的任务技能正文，调用 [AgentWrapper](../../reme/components/agent/agent_wrapper/base.py)。`read_inbox` 仅在当前任务内可用 |
| [回归测试](../../tests/unit/test_context_layer.py) | 使用模拟模型和合成日志，验证 Local、SQLite、重启恢复、授权、索引和清理 |

<a id="watcher-restore"></a>

### 如何复用 Rust Watcher

1. **保存。** [`chunk.cursor_at(offset)`](../../rust/reme_engine.pyi) 将单个源文件的 `FileCursor` 编码为 JSON 字节，包含 `stamp`、`offset` 和 `signature`。Watcher 通过 FileSystem 保存各会话进度后，调用一次 `reader.ack(batch, offsets)`，字典只含本批成功提交的文件和位置。写入冲突时重读核对，不能覆盖更新的进度。
2. **恢复。** [`reader.restore()`](../../rust/src/watcher/jsonl.rs) 接受完整的 `JsonlCheckpoint`。启动时按配置的根目录校验来源和路径，将各文件的相对路径及 `FileCursor` 组装成 `files`，连同 `root` 和 `resume_after: null` 编码为 JSON 字节，在首次 `poll()` 前恢复一次。轮询顺序重启后重新计算，文件读取位置各自保留。

这样只在启动时汇总进度。正常采集无需每次序列化或写回其他会话的 Cursor。
