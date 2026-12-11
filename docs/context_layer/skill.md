# Skill：把记录、整理、提醒拆开

本文定义目标技能行为。技能告诉 Agent 怎么做，工具与运行时代码负责限定目录、固定批次、保存文件和处理重试。

## 1. 技能总表

| 技能 | 只负责什么 | 主要工具 |
| --- | --- | --- |
| record-memory | 从事件中提炼值得保留的新信息，写本轮记录 | read_inbox_once、read_task、read_recent_memory、search_workspace、文件工具 |
| consolidate-memory | 持续整理一个绑定目录中的主题记忆 | read_inbox_once、read_task、list_memory、search_workspace、文件工具 |
| hands-up | 判断该不该提醒，去重后写一句简短提醒 | manage_reminder |
| manage-todo | 发现项目，查找、创建、修改 Todo，维护进展 | manage_todo |
| manage-next-wakeup | 判断继续、调整下次唤醒或结束 | manage_next_wakeup |
| manage-connector | 查看来源、接入 SSE、调整输出接收者 | manage_connector |
| manage-context-agent | 调整预设，创建和管理新的 Context Agent | manage_context_agent；需要新来源时搭配 manage_connector |

待办统一由 `manage-todo` 技能和 `manage_todo` 工具管理，包含项目发现、条目与进展维护。用户提出的想法，有明确行动时再创建 Todo；值得保留的背景或思考交给记忆技能整理。

auto_memory 使用 record-memory + hands-up；auto_dream 使用 consolidate-memory + hands-up；auto_project 在 OVERVIEW.md 背景下使用 consolidate-memory + manage-todo + hands-up；auto_research 使用 OVERVIEW.md、consolidate-memory + hands-up，需要 ReMe 联网检索时显式配置可选 dashscope_search。定时记录和自主跟进仍由这些技能组合，不另建一套记录逻辑。

此表列的是技能主要依赖，不等于 Agent 的全部 ReMe 工具。Chat 通知分支的 submit_notice、前台位置读取 list_locations，以及完整绑定清单另见 [tool.md](./tool.md)。

## 2. record-memory

### 第一步：一次取出本轮完整材料

调用一次 `read_inbox_once()`，读完返回的所有事件正文、附件内容及图片。保留事件来源、原始时间和原文件路径，不能只读 description 就认为材料处理完了。

本轮批次由 Inbox 提前准备，不在处理中再次取新事件。返回内容不完整或附件读取失败时，本轮报错重试，不能忽略失败材料后确认完成。超大输入如何拆分见 [context.md](./context.md)。

### 第二步：读取用户需求

调用 `read_task()`，了解记录范围、用户偏好、提醒条件和遗忘要求。任务要求来自当前 Agent 的 `TASK.md`，每轮重新准备，不能长期沿用创建时的旧模板。

### 第三步：提炼信息并核对历史

只在本轮给出的 `{daily_dir}` 内检索历史。

- 先提炼本轮涉及的事项、关键词、进展、更正和决定。
- 调用 `read_recent_memory()`，默认读取最近 10 条已提交记录，避免刚记录过又写一遍。
- 需要补充历史时，合并关键词或正则，用 `rg` 最多检索 3 次；每次显式指定 `{daily_dir}`。
- 可选调用 `search_workspace` 做 BM25 或 embedding 检索；工具由代码限制在同一目录。没有 embedding 配置时使用 BM25。
- 已有足够依据或没有相关历史就停止，不为了凑次数继续检索。

3 次是 `rg` 的技能约束，不代表任意原生 Shell 都已被代码可靠计数。`search_workspace` 的目录限制是工具端保证，区别见 [context.md](./context.md)。

### 第四步：记录新信息

结合本轮事实、关键词搜到的历史和最近记录，只把与用户有关、值得保留的新信息写入 `{record_path}`。

正文用简洁 Markdown 和大白话。同一件事合并叙述，不重复记录，不记录用户不需要的信息。没有新信息时无需创建空记录，仍可完成本轮；约定的定时提醒由 `hands-up` 单独判断。

可以结合历史与本轮事实作有价值的推理，帮助理解进展、判断影响或决定下一步。明确标注推断，并简述依据；不能把未验证的方法、猜测或建议写成确认事实。区分事件时间、采集时间和记录时间。

记录正文不再写 `reminder_priority`、`reminder_message`、已读或投递状态。写后回读，核对事实、时间和含义；文件读写继续遵守工作区范围及版本约束。

## 3. consolidate-memory

目标是持续更新 `{memory_directory}` 中仍然有用的记忆，例如个人偏好、可复用方法、项目知识或研究结论。

1. 调用 `read_inbox_once()` 并读完本轮完整材料。如果本轮组合的前置技能已经读过，复用同一份返回内容。
2. 调用 `read_task()` 获取本轮要求；已读取时复用同一轮快照。
3. 若绑定了 `{overview_path}`，读完 `OVERVIEW.md`，了解目标、背景和已有主题入口。
4. 调用 `list_memory()` 获取绑定目录中所有主题的 name、description 和 path，选择相关主题读完。
5. 只在 `{memory_directory}` 中搜索历史。`rg` 最多 3 次；`search_workspace` 可选，代码限制为同一目录，链接展开也不能跨出去。
6. 更新值得保留的主题：优先原地更新，删除无用或已失效内容，谨慎新增，合并重复主题，修复受影响的目录内链接。
7. 回读改动，核对事实、时间、范围、来源及受影响的链接，修正发现的问题。

“删除久远记忆”按是否仍然有用判断。过时的临时状态可以清理；仍有效的长期偏好、关键决定和方法不能只因为时间久而删除。用户的新要求或遗忘要求优先。

Personal、Procedural、Wiki、项目、研究分别绑定自己的目录。默认不跨目录搜历史；本轮明确提供的来源材料仍可阅读。需要多类整理时分成独立的目标会话。

主题 Markdown 保留 `name`、`description` 元数据；`OVERVIEW.md` 是普通 Markdown。项目、研究可先把简短信息放进概况，积累到足够内容后再拆主题，不要求首轮编造完整介绍。

## 4. hands-up

这就是草稿里的 proactive 提醒技能，只负责提醒判断与提醒内容。

1. 读取本轮已获取的任务要求和结果；独立使用时先调用 `read_task()`。
2. 调用 `manage_reminder(action="read")`，默认查看同一提醒目标下最近 10 条已提交提醒，包含已读和未读。
3. 按任务条件决定是否提醒。无新价值、普通整理、未满足条件时保持静默；不能因为写了记忆就一定提醒。
4. 与最近提醒比较同一件事的进展。相同内容不重复；新更正、新结果或需要重新决定的事项可以提醒。每次约定的定时提醒按各次计划时间分别判断。
5. 需要提醒时，调用 `manage_reminder(action="add", priority=..., messages=...)`，本轮最多新增一条，用一句大白话简洁说清用户该关注什么。

优先采用用户指定的等级。否则，`P0` 表示约定时间或条件已到、或需要立即处理；`P1` 表示重要进展或需要用户决定；`P2` 表示可以稍后看的有用信息。详细依据放正文，提醒中不塞内部路径和处理过程。

仅查看最近 10 条是语义去重的默认范围。对更早的同一事项有明确线索时，可以定向读取；不能宣称已检查全部历史。

## 5. manage-todo

先用 `manage_todo(action="list_project")` 发现项目，再查相关条目。维护已有 Todo 时先 `get`，读完全部进展；优先复用条目，有新事实再追加或更正进展。

动作与参数严格遵循 [tool.md](./tool.md)：`list_project`、`list`、`create`、`get`、`update`、`update_progress`。默认查询包含已关闭条目，避免漏掉已完成事项而重复新建；关闭和重开都通过 `update`。

后台默认沿用当前代码的自动修改边界：可维护未关闭 Todo 的进展，有明确开工证据时可设 `in_progress`。创建、关闭、重开、改正文、改项目或改期限，须有任务中的明确授权；否则通过 `hands-up` 提出具体建议。这是工具按任务授权检查的规则，不能只靠技能约束。

## 6. manage-next-wakeup

根据任务目标、最新证据、结束条件和截止时间，决定下一步。

- 严格一次性的任务：完成后结束；失败交给框架重试。
- 允许自主继续的任务：需要跟进时调用 `manage_next_wakeup(action="update", sleep_time=300)`，表示本轮成功后 300 秒再执行。
- 已达成、确认失败、取消或到期时调用 `manage_next_wakeup(action="finish")`。
- 循环任务没有修改时沿用默认间隔；按需跟进的一次性任务没有申请继续时，成功后自动完成。

每轮只作一个最终决定，成功提交后生效。常规定时 Cron 和事件订阅不通过这个工具结束或改时间；它们由 `manage_context_agent` 管理。

## 7. manage-context-agent 与 manage-connector

按下面顺序完成用户交代的工作。

1. 先查看已有预设与动态任务，能调整已有任务就直接调整。例如更新 `auto_research.topics` 数组，或 `auto_project.projects` 的 `name -> list[path]` 映射。
2. 缺少目标任务时创建 Context Agent，写清 TASK.md、背景、输入方式、提醒条件和结束条件。
3. 需要 SSE 时，先确认接收 Agent 存在，再用 `manage_connector` 复用或创建订阅；已有 Codex、Claude Code、截图、财联社来源直接调整对应输出。
4. 核对保存后的设置、Connector 状态、收件箱、运行结果与提醒状态。配置保存、连接建立、实际处理完成是三种不同结果。

例子：“财联社有我关注的 AI 公司消息时提醒我。”先给研究预设增加主题，写清判定条件，再把已有财联社输出接到该 Agent；必要时补充 Web Search。不能只创建一个订阅就声称研究任务已经正常工作。
