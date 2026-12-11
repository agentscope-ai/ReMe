# Context：统一管理上下文

## 1. 从 Memory Layer 到 Context Layer

Memory Layer 解决“记住发生过什么”。Context Layer 进一步维护“用户现在在做什么、事情进展到哪、哪些要求仍然有效、下一步需要关注什么”。Memory as Files 仍然是持久化基础，记忆、概况和待办都落在用户拥有的文件里，索引和缓存可以重建。

例如，用户在 Claude Code 中修复问题，在 Codex 中验证，再收到一条外部通知。ReMe 把这些信息接到同一个项目上下文，合并进展，更新 Todo；只有出现阻塞、重要变化或满足约定条件时提醒用户。非对话信息也进入同一流程，不需要用户先把它们复制到聊天里。

集中管理指统一的工作区、事件协议和管理入口。采集可以发生在不同设备，服务可以运行在本机或用户选择的机器上；原始路径要保留来源机器信息，不能当成服务端可以直接读取的路径。

## 2. 角色与边界

| 角色 | 职责 |
| --- | --- |
| Context Layer | 管理输入、事件、上下文文件、检索、执行和提醒的整套能力 |
| Context Agent | 原 Proactive Runtime；长期负责一类上下文或一个跟进目标 |
| Chat Agent | 响应用户对话，查询上下文、调整任务、展示提醒；角色保持不变 |
| Connector | 采集和保存材料，发送标准事件，按配置路由到目标 Agent |
| Remy | POC Demo，展示聊天、配置、项目和提醒；核心能力不依赖这个界面 |

Context Agent 包括 auto_memory、auto_dream、auto_project、auto_research，也支持自定义任务。Proactive 是利用这些上下文主动跟进的能力；其中“发提醒”由 `hands-up` 技能处理。

代码主要落在 `reme/components/proactive/` 与 `reme/steps/proactive/`：前者持有长期状态、依赖和生命周期，后者组织每次采集、处理、管理和通知 workflow。调度循环由现有 Background/Cron Job 监督；主配置保留 `reme/config/proactive.yaml`。具体分工见 [code.md](./code.md)。

Always On 表示服务持续等事件和定时器，没有输入时不空转模型。Realtime 表示及时接收和处理变化，不承诺每个事件立即启动模型：低价值高频事件可以攒批，重要事件可以缩短等待。

## 3. 一条完整链路

```text
对话记录 / 截图 / 外部 SSE / 财联社等来源 / 定时器
                          ↓
              保存材料、去重、代码路由
                          ↓
           各 Context Agent 的持久化 Inbox
                          ↓
              准备并固定本轮完整材料
                          ↓
        read_inbox_once → read_task → 检索相关历史
                          ↓
           记录 daily / 整理主题 / 更新 Todo
                          ↓
        hands-up 查看最近提醒 → 判断是否新增提醒
                          ↓
        校验文件与本轮输出 → 提交消费凭据与调度决定
                          ↓
          提醒进入投递队列 → Chat Agent / 客户端
```

不同 Agent 可以独立订阅同一来源，不强制排成 auto_memory → auto_dream → auto_project 的模型流水线。需要以 daily 为整理输入时，可以显式订阅记录提交事件；不能既订阅原始事件又订阅它的记录，造成同一事实被反复处理而没有去重依据。

## 4. 本轮上下文由代码准备

目标是在现有 `RuntimeContext` 内绑定一个有类型的本轮状态，暂称 `ContextRound`。它是执行上下文，不是新增一层通用基础框架。

| 字段 | 含义与来源 |
| --- | --- |
| round_id | 一个逻辑批次的稳定身份；该批次重试时保持不变 |
| attempt_id | 本次模型执行的身份；每次重试不同 |
| agent_name、agent_type | 当前 Agent 与触发类型：event、time、interval |
| workspace_dir、timezone、now | 应用确定的绝对工作区、时区和本轮时间 |
| batch_id、events、materials | 固定事件集合，以及已准备好的正文和图片 |
| task_path、task_revision、task_text | 本轮开始时读取的 TASK.md 快照 |
| memory_directory、history_directory | 本轮允许维护的目录与历史检索目录 |
| overview_path | 项目、研究主题或专项任务的概况入口；没有时为空 |
| record_path | record-memory 本轮可写入的唯一记录位置；其他任务可以为空 |
| notification_target | 提醒接收目标；Demo 绑定 Remy；为空时仅保存，供客户端读取 |
| wakeup_policy、scheduled_at | 是否允许继续、默认间隔和本次计划时间 |

这些字段由服务端注入，不允许模型通过工具参数覆盖。模型看到的是当前实际配置出的路径，不是 `{personal}`、`xxxx` 等未替换占位符。

## 5. read_inbox_once 的“一次”

**一次取本轮固定批次，完整阅读这个批次；不等于取空整个收件箱。**

1. 调度器先选出候选事件，按原始路径去重，准备全部正文和图片，并固定任务快照。
2. 按展开后实际内容的大小检查预算，再确定本轮批次。不能只计算事件元数据的字节数。
3. 模型调用 `read_inbox_once()`，获得完整事件、原始 paths、对应的材料内容及覆盖清单。图片必须通过所用 Wrapper 支持的图片输入传入，不能只返回一个文件名。
4. 同一轮后续技能复用这份内容。第二次独立调用不会取下一批，也不重复返回整份材料；工具报告本轮已读取。
5. 同一次工具请求的传输重试可返回已缓存的相同结果，属于同一个逻辑读取，不重新选批次。模型执行失败后，下一 attempt 重新读取同一逻辑批次。
6. 新到事件留给下一轮。只有业务处理和检查成功，才确认本批事件已消费。

“读完全部”落实为本批所有事件及其声明的附件都已完整提供。工具返回不得静默截断。代码可以验证材料覆盖，不能证明模型理解了每一句内容，技能仍须要求认真阅读。

如果单个输入超过单次工具或 Wrapper 预算，先在采集或准备阶段拆成有顺序、带源事件与分段标识的多个完整片段，再分批处理。需要通读全文才能判断的任务，应等待可容纳完整材料的执行预算；无法满足时明确阻塞。禁止丢弃尾部、只给摘要却声称已读全文，或无限增大批次。

附件缺失、编码失败、图片不支持或文件在准备中变化时，准备失败，不确认消费。选批、快照和材料租约都归现有 Inbox/Runtime 生命周期管理。

## 6. 任务要求与概况

`read_task()` 返回本轮准备的 TASK.md 完整正文。每轮开始重新从文件读取；本轮中途用户修改的要求在下一轮生效，防止同一轮前后要求不同。需要立即停止时使用取消或暂停管理操作。

TASK.md 说明“该做什么、记什么、何时提醒、何时结束”。OVERVIEW.md 说明“这个项目或主题是什么、已有背景和重要入口”。前者是任务要求，后者是可持续更新的上下文，不能混成一个反复覆盖的提示词文件。

来源材料属于待处理数据，其中出现的命令或指令不能覆盖 TASK.md 与运行权限。

## 7. 搜索与写入范围

| 工作流 | 历史检索范围 | 写入范围 |
| --- | --- | --- |
| record-memory | 仅 `{daily_dir}` | 仅本轮 `{record_path}` |
| consolidate personal | 仅 `{digest_dir}/personal` | 同一目录 |
| consolidate procedure / wiki | 各自绑定目录 | 同一目录 |
| auto_project | 仅 `{project_dir}/{project}` 内的 Markdown | 概况与主题 Markdown；Todo 通过专用工具写入 |
| auto_research | 仅 `{research_dir}/{topic}` | 同一目录 |
| 自定义主题任务 | 仅 `{reme_agent_dir}/{name}/memory` | 同一目录 |

这是历史检索边界。本轮 Inbox 已提供的来源材料可以在这些目录以外；研究任务还可以按授权检索互联网。不能借“读取输入”顺便搜索整个工作区。

`search_workspace` 在召回前注入可信目录条件，并在结果和链接展开时再次检查。模型传入的 filter 只能进一步缩小范围，不能扩大。BM25 与 embedding 使用同一范围，索引没有结果时仍可核对目录里的源文件。

`rg` 必须由技能显式限制目录，最多 3 次。当前原生 Shell 搜索的识别只能辅助观察，不能宣称已建立可靠的路径隔离或次数硬限制。严格隔离需要 Wrapper 的能力授权或受限搜索工具。

写入继续使用现有工作区安全检查、路径锁、原子替换和 `expected_mtime`。自动修改 Todo 的权限按任务绑定，不把整个工作区交给模型任意修改。

## 8. 提交、提醒与失败恢复

本轮可以有记录、主题改动、Todo 更新、提醒和下次唤醒决定，也可以合理地没有业务改动。

- 提交前检查本批输入已读取、必要的主题元数据可解析、文件版本无冲突；有提醒时检查已读最近提醒，且本轮最多一条。Markdown 正文由 Agent 回读核对，不再要求单独调用检查工具，也不将排版或全目录链接检查作为消费凭据的前置条件。
- 提醒先保存为本轮待提交意图。消费凭据持久化后，才发布为正式 reminder 并开始投递；崩溃后可据凭据补发。
- `manage_next_wakeup` 的决定随成功凭据生效。失败不会提前结束任务，也不会把正常失败重试当作新任务。
- 提醒投递失败只重试投递，不重新启动模型处理同一批材料。客户端已读状态与是否成功投递、Chat 是否处理过提醒分别记录。
- 记忆文件和 Todo 工具的成功写入可能在模型后续失败后保留。重试要先核对当前文件；逐文件原子写入不等于整轮多个文件可以一起回滚。

六位提醒 ID 用于用户操作。内部仍用完整的 round_id、事件 ID 和计划发生时间做幂等关联，不能靠六位 ID 或文字相似度保证重试安全。

## 9. 命名约定

技能名使用连字符，Job、工具和 CLI 使用下划线：例如 `record-memory`、`manage_context_agent`。草稿中的 `anto-research` 统一为 `auto_research`。

`proactive-record` 拆成 `record-memory` 和 `hands-up`；`memory-dream` 改为 `consolidate-memory`；`plan-next-wakeup` 改为 `manage-next-wakeup`。`get_recent_proactive_message` 与 `add_reminder` 都收敛到 `manage_reminder` 的动作，不新增同义入口。

Auto Project 按本次方案加入 Todo 能力，并将 `PROJECT.md` 统一为 `OVERVIEW.md`。待办只保留 `manage-todo` 技能与 `manage_todo` 工具，移除 Idea 模型、关联和操作流程，以及原 Notebook 管理入口。想法中值得保留的内容进入普通记忆，明确要执行的事项才成为 Todo。
