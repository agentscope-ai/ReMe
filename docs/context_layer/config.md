# Config · 预置流程和工作区配置

<a id="projects"></a>

## 在项目 Agent 里配置工作目录

[default.yaml](../../reme/builtin/config/default.yaml) 已声明 `components.context_agent.project_context_agent`。应用初始化时，[ProjectContextAgent](../../reme/components/context_agent/project.py) 从 `projects` 读取「项目名 → 工作目录列表」。默认值为 `{}`，没有目录会命中。下面的例子把三个工作目录归到同一个 `reme` 项目。

```yaml
components:
  context_agent:
    project_context_agent:
      backend: project
      projects:
        reme: [/work/ReMe2, /work/ReMe3, /srv/reme]
        axon: [/work/Axon2]
```

- **配置归属。** 只在这个实例下维护路径。修改 `projects` 后重新启动应用，新配置即生效。多个客户端连接同一服务时使用相同的映射。工作区里不另存绑定表。
- **路径校验。** 每个项目名对应一个绝对路径列表。使用对话发生时的路径格式，支持 POSIX 和 Windows。相同项目下重复的根目录只算一次。同一根目录分配给两个项目时，初始化报错。路径只用于匹配，不会访问对应的本机文件，也不授予访问权。
- **逐轮匹配。** `match_project(working_directory)` 按完整路径段匹配根目录和子目录。嵌套时取最深的根。`/work/ReMe2/reme/core` 命中 `reme`，`/work/ReMe20` 和未知目录均不命中。
- **按会话汇总。** `project_names(working_directories)` 按首次命中顺序去重。一段会话可以关联多个项目。[上下文索引](./code.md#context-index)用它重算历史会话的项目归属，无需改写会话文件。

<a id="config"></a>

## 三条核心流程共用两种 Watcher

| 启动方式 | 继承自 | 能力 |
| --- | --- | --- |
| `reme start config=file_system` | — | [文件系统](../../reme/builtin/config/file_system.yaml)、检索、索引维护，无需模型 |
| `reme start` 或 `reme start config=default` | `file_system` | [默认配置](../../reme/builtin/config/default.yaml)增加两种会话监听、三条整理流程和项目映射 |
| `reme start config=studio` | `default` | [Studio](../../reme/builtin/config/studio.yaml) 增加 Web 界面、对话和编辑器 |
| `reme start config=connector` | `file_system` | [独立截图](../../reme/builtin/config/connector.yaml)，默认关闭 |

默认配置需要 `reme-ai[core]`，Studio 需要 `reme-ai[core,studio]`。启动前确认两个来源目录和模型服务。Watcher 读取本机日志，整理任务会将选中的对话交给所配置的模型。

| 环境变量 | 用途 |
| --- | --- |
| `REME_CODEX_SESSIONS` | Codex 日志根目录，默认 `~/.codex/sessions` |
| `REME_CLAUDE_PROJECTS` | Claude Code 日志根目录，默认 `~/.claude/projects` |
| `LLM_BACKEND`、`LLM_MODEL_NAME` | 模型接口和模型名，预设使用 OpenAI 兼容接口 |
| `LLM_BASE_URL`、`LLM_API_KEY` | 模型服务地址和密钥 |

Job 的 `steps` 和 `init_steps` 用 `backend` 指定 Step 注册名。例如 `watch_codex` 和 `watch_claude` 都使用 `harness_watch_step`，由 `connector` 选择采集来源。对应文件见 [Step 目录与 Job 对照](./code.md#step-layout)。

`agent_names` 指定候选收件人。每个 `run_*` Job 绑定一个 Context Agent，实例再绑定同名 Inbox。任务说明固定在 `remefs://agents/{name}/TASK.md`，无需配置。Auto Memory 和 Dream Project 有新输入就唤醒，其余按时检查。周期可在各 Job 中配置。

三个预置实例的 `job_tools` 都包含[ReMe Core 列表](./tool.md#reme-core)中除 `apply_patch` 外的七个工具，以及 [Context Layer](./tool.md#context-layer) 的 `read_inbox`。只有 Dream-Global 额外绑定 `manage_reminder`。

各收件箱默认绑定 `file_system: default`。`components.inbox.<实例名>.group_by` 决定[哪些轮次可以一起领取](./inbox.md#grouping)。空列表表示不分组。`max_turns_per_run` 限制整批轮数，与 Watcher 单次投递的行数上限独立。

每个 `run_*` Job 只需一个 [`run_context_agent_step`](./agent.md#prepare)。Agent 从同名 Inbox 取得 FileSystem，领取一批、准备入口并在执行完成后确认。下面节选自 [default.yaml](../../reme/builtin/config/default.yaml)。

```yaml
jobs:
  run_auto_memory:
    backend: cron
    cron: "*/5 * * * *"
    wake_on: inbox.auto_memory
    coalesce_seconds: 1
    steps:
      - {backend: run_context_agent_step, context_agent: auto_memory}
```

要调整存放位置，在继承预设的配置里改目录名即可。例如下面的配置会同时更新会话入口、索引来源和工具可读范围。普通调用仍然不能写会话入口。

```yaml
extends: default
auto_memory_dir: handoffs
project_dir: notes/projects
```

内置配置中的 `source_dirs` 和文件权限列表可以引用目录设置，例如 `project_dir` 和 `resource_dir/codex`。显式的 `remefs://` 路径固定不变。为避免扩大权限，普通笔记目录不能与会话原文、交接记录、全局记忆或私有状态目录重叠。覆盖列表会替换整份列表，权限列表设为 `[]` 表示不给相应权限。

Dream-Global 的实例名是 `dream_global`，`topic_name: global` 表示全局偏好和稳定个人信息。入口直接用 `remefs://{dream_global_dir}/OVERVIEW.md`，草稿放同目录的 `drafts.md`。只有另行配置的主题才使用子目录，例如 `remefs://dream_global/release/OVERVIEW.md`。各实例只写自己的文件。`list_context(type="global")` 只列根目录的全局入口，扩展主题可按路径用 `search` 查询。

## 哪些配置影响运行

| 范围 | 约定 |
| --- | --- |
| 采集 | 每个 Watcher 读取已授权的本地日志目录。首次 `end` 跳过已结束的历史，`beginning` 从头导入。重启优先恢复已有进度 |
| 单条消息 `max_message_chars` | 两个 Watcher 均可单独设置正整数，默认 1000。超长文本保留前后各 500 个字符，奇数上限时开头多留一个。只影响新采集的副本，图片和省略提示不占额度 |
| 应用语言 `language` | `zh`、`zh-CN`、`zh_TW` 等使用中文，其他值和空值使用英文。`PromptHandler` 从 [base.yaml](../../reme/components/context_agent/base.yaml) 读取初始任务和每批执行说明。启动时只补齐缺失的 `TASK.md` |
| 任务技能 `skills` | 填[内置技能名](./skill.md)，初始化时按应用语言从安装包加载。三个实例共用 `record-skill` 和 `index-skill`，只有 Dream-Global 另用 [reminder_skill](./skill.md#reminder) |
| 概览查询 | [list_context](./tool.md#list-context) 绑定独立的 [context_index](./code.md#context-index)。查询的 `group_by` 决定列表展示方式，不改变 Inbox 分批和文件布局 |
| 概览读取 | [文件系统配置](../../reme/builtin/config/file_system.yaml) 的 `fs_shell_step.read_paths` 已含 `remefs://project`。Context Layer 预设补入 `remefs://auto_memory` 和 `remefs://dream_global`。`session_paths` 只允许显式指定的会话 JSONL 文件，私有游标和活动记录不在授权范围内。回查原文需传入引用的 `expected_generation`，当前收件批次的原样命令自动校验代次。读取时与调用方权限取交集，无需增加写权限 |
| 记录写入 | 仅整理记录的 Agent 需要用 `python` 取得文件版本并按版本写入。限制在本次任务的目标文件，接手人查看概览只需 `list_context` 和 `shell` |
| 任务 | [manage_agent](./tool.md#manage-agent) 只修改实例运行开关。`enabled`、`enable_serve`、`service.jobs` 限制 Job 可见范围，内部执行 Job 不对外提供 |
| 额外来源 | 核心预设不绑定独立截图 MCP。[工作日记插件](./plugin.md#config)单独配置订阅、工具和调度 |
| 文件与索引 | 接手的 Agent 要按关键词或标签查记录时，在 `job_tools` 加入 [`search`](./tool.md#search)。关键词、标签、文件图共用 `note_sources`。`context_index` 仅从三个配置目录提取入口，通过 FileSystem 读取 [Watcher 的会话活动](./harness_watch.md#messages)，由 `project_context_agent` 匹配项目。两组索引都跟随目录设置。原始 JSONL 不进入正文索引 |
| 维护 | `refresh_indexes` 增量刷新四个索引。`reconcile_indexes` 启动时校验，按应用时区每天 03:00 校验后执行[清理](./harness_watch.md#retention)。`image_ttl_days` 和 `session_ttl_days` 分别控制图片和原文的保留天数，设为 `null` 即永久保留该类副本 |
| 存储 | 通过 FileSystem 访问 Storage。换成 SQLite 或远端存储仍需由来源端的 Watcher 读取原生对话 |
