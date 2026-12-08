# Auto Dream

Auto Dream 直接读取 Codex 和 Claude Code 的新增事件，持续维护 Personal、Procedural 和 Wiki 三类长期记忆。每个 Markdown 文件代表一个子主题；文件里只保留当前有效且有用的信息。

## 输入与默认开关

| 任务 | 输入 | 目标目录 | 默认状态 |
| --- | --- | --- | --- |
| auto_dream_personal | Codex、CC 的 MD 对话，与 Auto Memory 使用同一份资料 | digest/personal/ | 开启 |
| auto_dream_wiki | 同上 | digest/wiki/ | 开启 |
| auto_dream_procedural | JSONL 执行记录，含工具参数、结果和对话 | digest/procedure/ | 关闭 |

目录遵循 `digest_dir`。采集一次，按原始 cwd 生成 MD 分片，分别投递给 Auto Memory、Notebook Follow-up、Personal、Wiki 和 Auto Project；各自有独立收件箱和处理进度。

用 `reme start config=proactive` 启动；`proactive_cc` 和 `proactive_as` 使用相同的工作流。Procedural 需要同时开启执行开关，并在 Codex/CC 的 trace 输出接收名单中加入 `auto_dream_procedural`。默认不投递 JSONL，因此不会为关闭的任务积压资料。采集和路由配置见 [Auto Resource](./auto_resource.md)。

## 数量或时间触发

三个 Dream 使用相同的默认配置，各自独立判断：

```yaml
event_trigger:
  pending_turns_threshold: 20
  max_interval_hours: 6
```

收件箱有内容，并且满足下列任一条件时执行：

- 未处理的完整问答轮数 **超过 20**，即从 21 轮起触发。
- 距离上次成功处理 **超过 6 小时**。

一轮问答以来源的稳定会话和轮次标识计数，中间进展、工具调用、图片和资源文件不额外计数。同一轮在多个采集批次中出现不会重复计数。采集端发布完成轮次标识，调度器只看收件箱元数据，不读取 MD 或 JSONL 正文来猜数量。

第一次没有成功记录时，从第一条事件的入箱时间起算；来源中的历史时间不影响等待时间。空收件箱不运行。失败不推进成功时间，按现有退避规则重试。

触发时先将选定的输入 ID 写入任务的 `event_batch.json`，再领取输入和执行模型。每批遵守收件箱的条数和字节上限；成功后和重启时，根据待处理输入过滤这份选择。首次执行失败也能保留原批次边界，期间新到的输入留给下一次判断。

阈值可通过配置或 Studio 的任务执行设置修改。事件任务设置 `event_trigger: null` 可恢复普通事件触发；批处理策略与单独的事件冷却间隔互斥。状态提供 `pending_turns`、`waiting_reason=waiting_batch` 和 `waiting_until`。

## 任务要求与 Skill

各任务的要求保存在 Runtime 目录下的 `TASK.md`。`reme/config/proactive.yaml` 中的 `initial_task` 只创建缺失文件，已有文件仍由用户控制。要修改要求，先用 `manage_proactive_runtime(action="status", agent_name=...)` 获取 `task_path`，再用工作区文件工具编辑该文件。每轮执行会读取当前文件，将正文和本轮新增事件放进 query，Agent 直接按这些要求执行。

- Personal 保留用户明确提供或确认的偏好、背景、协作方式和长期要求，注明适用范围。
- Procedural 保留经过实际验证的方法、前提、步骤、结果和失败边界。
- Wiki 保留有依据的概念、事实、结论、背景和适用范围。

三个任务共用 `memory-dream` Skill：先读新增事件，再调用 `list_memory` 看已有主题；用 Harness 内置关键词、正则搜索和 `search_workspace` 查找相关内容，尽量维护已有主题，没有合适位置再新建。

同主题原地更新，重复主题合并；清理已失效、被替代、重复、没有保留价值或用户要求忘记的内容。主题没有有效内容时删除文档。仍有效的旧信息继续保留，不能只因年代久或最近没用到就删除。冲突按原始表态、生效时间和适用范围判断。

维护 `name` 与文件名的一致性，`description` 用一句大白话准确概括正文。每个主题都要自包含，正文写清事实、条件、必要证据摘要和验证结果。需要溯源时，用普通文字记录来源类型、原始时间或会话和轮次标识。配置的 `resource_dir` 保存会过期的临时资料，长期记忆禁止链接其中的文件；相对 Markdown 链接用于其他 digest 主题，可以跨类别。合并、删除、更名时修复本类别引用，报告其他类别中受影响的链接。

## 公共 Markdown 检查

`memory-dream` 和 `proactive-record` 都使用私有工具 `check_markdown()`，不传参数。框架绑定本轮类别或输出记录，模型不选择目录和校验规则。

- digest 检查绑定类别所有主题的文件头、name、description、非空正文及本地链接，拒绝链接临时资源，无论资源仍存在还是已过期，并列出本轮变化；失败后重试也不能跳过遗留错误。
- proactive-record 检查提醒字段、合法等级、提醒内容和本地链接，允许合法的空正文。
- 合并或删除主题时检查受影响的引用；其他类别的反向引用作为告警报告。

按工具返回的错误修复，再检查，直到 `valid=true`。框架在确认消费输入前运行同一套校验；即使模型省略工具调用，格式错误也会使本轮失败，输入保留供重试。校验器检查结构和链接，事实是否真实、记忆是否有用仍需 Agent 核对原文。

## 提交一句提醒

检查通过后，有值得告知的变化时调用：

```text
submit_summary(messages="已把你确认的工作方式设为项目长期约定。")
```

只接收两个参数：`messages` 是字符串，只用一句大白话说明需要决策或同步的实质变化；`priority` 可省略，默认 P2。需要用户决策时用 P1，明确需要立即处理时才用 P0。

```text
submit_summary(priority="P1", messages="这个项目以后默认用中文还是英文，需要你确认。")
```

无变化、普通整理和小修小改不提醒；不调用或传空 `messages` 都不会新增提醒。工具只负责提醒，任务完成和收件箱消费由框架处理。提醒自动携带本轮实际修改的文件路径和运行来源；通知标识不是文件路径。提醒写入发件箱后由系统可靠投递，提交不代表用户已经看到。

修改内置 Skill 模板后需重启服务以刷新进程缓存。

## Auto Project

`auto_project` 是一个独立的事件型 Runtime，使用同一个 `memory-dream` Skill 和 `list_memory`、`search_workspace`、`check_markdown`、`submit_summary` 工具。
`memory_scope=project` 表示按项目整理；三个 Dream 的 `memory_scope` 分别是 `personal`、`procedure`、`wiki`。
框架为每个会话绑定目标，`list_memory` 不接受模型提供的目录。Auto Project 不绑定 Notebook 工具。

默认映射 `components.agent_runtime.auto_project.projects: {}`，因此不会启动项目整理会话。可以在首次启动的 YAML 中配置：

```yaml
components:
  agent_runtime:
    auto_project:
      projects:
        reme:
          - /Users/yuli/workspace/ReMe
          - /home/me/work/ReMe
        mobile:
          - /Users/yuli/workspace/ReMe/reme_studio/mobile
```

运行后映射保存在 `reme_agents/auto_project/config.json`，重启保留修改。Remy 使用 `manage-projects` Skill
创建或复用项目记忆 Runtime、管理项目路径，并接入 Codex、Claude Code 等 Harness 的对话记录。
Runtime 按项目维护长期记忆；新增项目通常复用默认 `auto_project`，独立执行设置才需要另建 Runtime。
也可以在另一个终端管理映射：

```bash
reme manage_projects action=list
reme manage_projects action=upsert project_name=reme 'paths=["/Users/yuli/workspace/ReMe","C:/work/ReMe"]'
reme manage_projects action=delete project_name=reme
```

项目名使用与 Notebook 相同的项目文件夹命名规则，支持中文并通过跨平台文件名校验。`paths` 是来源机器上的绝对目录，支持 POSIX、Windows 盘符和 UNC，不要求在服务器上存在。
匹配使用 `event.metadata.working_directory`，包含配置目录及其子目录，`ReMe` 不匹配 `ReMe2`。嵌套目录取最深的匹配；同一个根目录不能属于两个项目。
所有事件来源采用相同规则，无 cwd、无效 cwd 或未命中时跳过；空列表不匹配任何目录。

触发后，框架冻结本批输入的项目归属，逐项目创建新会话，分别校验和提交成功回执。普通项目错误保留输入并继续其他项目，最后统一报告失败。每次执行也会接纳新到达的待处理输入，一个项目持续失败不会阻塞其他项目的新事件。取消或整体超时仍结束执行。已完成输入不重复处理，重启或修改映射不会改变已冻结归属。
修改映射影响尚未冻结的输入，不回扫历史。删除映射保留项目文件。

每个项目的 Markdown 保存在 `project/{name}/`，路径遵循 `project_dir`。代码仅在缺失时创建空的 `PROJECT.md`，不覆盖已有内容；主题文件按需创建。
`auto_project.initial_task` 说明 `PROJECT.md` 是项目整体介绍和主题入口，要求从有依据的新信息逐步完善；它可以为空或使用普通 Markdown。
其他主题保留 name、description 文件头要求。目录加入 Markdown 索引监听；检索在排序前限定到当前项目。
与其他长期记忆一样，正文、图片、HTML 和来源元数据禁止引用临时资源，ACK 前再次校验。
