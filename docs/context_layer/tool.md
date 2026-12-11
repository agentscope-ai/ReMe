# Tool：参数与使用场景

本文是重构目标协议，尚未实施。范围是 ReMe 提供的工具，不包含底层运行环境自带能力。每个工具固定两张表：一张列全输入参数，一张列使用场景，每个场景只给一个完整请求例子。

“所有场景”按协议分支覆盖：每个 action、条件必填、默认与分页、筛选、清空、创建与更新、继续与结束，以及主要拒绝分支；不穷举所有文字和数字组合。

## 0. 阅读约定与工具总览

- 系统注入项不出现在模型参数 schema 中，例子只填写非注入参数；模型传入同名内部字段应被拒绝。
- `_agent_name`、`_memory_target`、`_inbox_turn`、`_allowed_paths` 沿用现有上下文机制；`_round_context` 和 `_todo_permissions` 是目标方案中的可信引用，尚未部署：前者提供 ContextRound 的 round_id、任务与目录，后者提供角色和任务授权。二者都不能由模型伪造。
- 参数表同时列出本工具消费的注入项；标注“Step 配置”的字段不是模型请求参数。Component 的 Ref、应用工作区、时区、日志元数据属于通用配置，不重复伪装成每次调用参数。
- 自动生成的 id、created_at、read_at 和返回游标属于结果或落盘字段；需要在后续请求中回传时，再作为对应操作参数列出。
- 本文示例采用 `工具名(JSON)` 表示调用；ID、revision、snapshot、run_id 均假定已由前一步实际返回。示例值不能替代真实返回值，系统前置条件写在场景和结果中。
- 非当前 action 的字段不应被静默忽略；条件不满足时返回明确错误。调度与日历日期按应用时区解释，外部事件时间必须带时区，并保留各来源时间的原意。

目标 Agent 工具为 12 个核心工具和 1 个可选联网工具；第 14 节另列公共门面，公共门面不是默认模型工具。

| 工具 | 用途 |
| --- | --- |
| read_inbox_once | 获取本轮固定事件及完整材料，不推进到下一批，也不确认消费 |
| read_task | 读取本轮 TASK.md 的完整快照，模型不传 Agent 名或文件路径 |
| read_recent_memory | 只读取本轮绑定 daily 目录中最近已提交的完整记录，默认 10 条 |
| list_memory | 直接从绑定目录列出主题 path、name、description，模型参数为空对象 |
| search_workspace | 检索工作区已有内容 |
| manage_reminder | 读取最近提醒，按需新增提醒 |
| manage_todo | 唯一待办工具，对应 manage-todo 技能 |
| manage_next_wakeup | 仅供当前允许自主继续或循环执行的 interval 任务，决定下一次时间或结束 |
| manage_connector | 管理现有采集来源与 CloudEvents SSE 订阅 |
| manage_context_agent | 统一管理预设和动态 Context Agent |
| list_locations | 现有 location_list 改为 list_locations |
| submit_notice | 现有 submit_chat_reply 改名为 submit_notice，保持发送/静默语义，仅 Chat 通知临时分支可用 |
| dashscope_search（可选） | 可选的 ReMe 联网检索工具，名称保持不变 |

普通 Markdown 不再要求独立 check_markdown。主题元数据由现有解析逻辑处理；Todo、提醒、路径和版本约束由对应工具及文件层负责。

## 1. read_inbox_once

获取本轮固定事件及完整材料，不推进到下一批，也不确认消费。模型参数为空对象。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 是 | 本轮固定批次、任务快照、round_id、目录和执行策略的可信引用；不向模型暴露此对象。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 正常读取已准备的文本事件 | `read_inbox_once({})` | 返回本批 events、原始 paths、全部文本和覆盖清单。 |
| 本批包含图片 | `read_inbox_once({})` | 前提：系统已准备图片输入；同一次调用提供文本和图片，不只返回图片文件名。 |
| 读取定时器触发的批次 | `read_inbox_once({})` | 前提：系统准备了到期事件；保留计划时间和来源，不用实际读取时间替换计划时间。 |
| 本轮第二次独立读取 | `read_inbox_once({})` | 前提：首次读取已成功；返回已读取提示，不重复返回材料，也不取下一批。 |
| 同一次请求发生传输重试 | `read_inbox_once({})` | 返回该逻辑请求缓存的同一结果，不重新选批次。 |
| 调用身份或轮次已过期 | `read_inbox_once({})` | 拒绝读取其他轮次；缺失附件或超大未准备输入应在启动模型前阻止执行。 |

没有新输入时由调度器等待，不为了得到空结果启动 Agent。结果不得静默截断；完整材料预算规则见 [context.md](./context.md)。

## 2. read_task

读取本轮 TASK.md 的完整快照，模型不传 Agent 名或文件路径。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 是 | 本轮固定批次、任务快照、round_id、目录和执行策略的可信引用；不向模型暴露此对象。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 读取事件处理要求 | `read_task({})` | 前提：本轮为 event；返回 task_path、revision、完整 text。 |
| 读取固定日程的要求 | `read_task({})` | 前提：本轮为 time；使用当前任务快照与本次计划时间。 |
| 读取专项跟进目标和结束条件 | `read_task({})` | 前提：本轮为 interval；返回该任务本轮已固定的要求。 |
| 同轮再次核对要求 | `read_task({})` | 返回同一任务快照；中途外部编辑从下一轮生效。 |
| 没有有效本轮上下文 | `read_task({})` | 拒绝调用；TASK.md 缺失或空白在准备阶段返回明确错误。 |

## 3. read_recent_memory

只读取本轮绑定 daily 目录中最近已提交的完整记录，默认 10 条。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| offset | integer | 否 | 否 | 默认 0，必须 >=0；按已提交时间倒序分页。 |
| limit | integer | 否 | 否 | 默认 10，范围 1..100。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 是 | 本轮固定批次、任务快照、round_id、目录和执行策略的可信引用；不向模型暴露此对象。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 读取最近 10 条 | `read_recent_memory({})` | 返回完整记录正文、total、offset、limit、next_offset，不含未提交草稿。 |
| 继续读取下一页 | `read_recent_memory({"offset":10,"limit":10})` | 前提：上一页返回 next_offset=10；只读取后续记录。 |
| 只核对最近 3 条 | `read_recent_memory({"limit":3})` | 缩小历史读取量。 |
| 目录尚无已提交记录 | `read_recent_memory({})` | 返回空 items，不生成一份占位记忆。 |
| 记录正文超过本次返回预算 | `read_recent_memory({"limit":10})` | 只返回装得下的完整条目，明确实际数量和 next_offset，不截断单条。 |
| 页大小超过上限 | `read_recent_memory({"limit":101})` | 拒绝非法分页参数。 |

## 4. list_memory

直接从绑定目录列出主题 path、name、description，模型参数为空对象。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 是 | 本轮固定批次、任务快照、round_id、目录和执行策略的可信引用；不向模型暴露此对象。 |
| _memory_target | object | 是 | 是 | 绑定的记忆类别、项目或研究主题；目录由配置推导，模型不能另传 path 扩大范围。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 列出 Personal 主题 | `list_memory({})` | 前提：系统绑定 personal；返回该目录的主题清单。 |
| 列出 Procedural 主题 | `list_memory({})` | 前提：系统绑定 procedure；只列方法记忆目录。 |
| 列出 Wiki 主题 | `list_memory({})` | 前提：系统绑定 wiki；只列知识记忆目录。 |
| 列出项目概况和主题 | `list_memory({})` | 前提：系统绑定项目 reme；OVERVIEW.md 标记 plain_markdown。 |
| 列出研究主题文件 | `list_memory({})` | 前提：系统绑定研究主题 ai_agents；仅返回该主题目录。 |
| 列出专项任务记忆 | `list_memory({})` | 前提：系统绑定 task；只列当前 Agent 的 memory 目录。 |
| 目标目录为空 | `list_memory({})` | 返回空 items，不编造主题。 |
| 发现无效主题元数据 | `list_memory({})` | 返回具体文件与 name/description 诊断，不把损坏文件默认为不存在。 |
| 模型试图选择其他目录 | `list_memory({"path":"digest/wiki"})` | 拒绝未定义参数；目录只能由系统绑定。 |

返回 directory、items、total；不依赖可能滞后的索引。OVERVIEW.md 是普通 Markdown，其余主题保留 name/description 约定。

## 5. search_workspace

检索工作区已有内容。Context Agent 的召回、结果和链接展开统一受本轮 history_directory 限制。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| query | string | 否 | 是 | 非空检索语句；关键词或自然语言均可。 |
| limit | integer | 否 | 否 | 默认 5，必须为正整数；期望返回的命中数量。 |
| min_score | number | 否 | 否 | 默认 0.0，表示不启用最低分过滤；不同召回方式的分数不在同一尺度。 |
| tags | string[] | 否 | 否 | 默认 []；有效标签任一命中，不扩大目录范围。 |
| start_date | string | 否 | 否 | 包含起始日，格式 YYYY-MM-DD。 |
| end_date | string | 否 | 否 | 包含结束日，格式 YYYY-MM-DD；与 start_date 同传时结束日不能更早。 |
| expand_links | boolean | 否 | 否 | 默认 true；是否展开关联 Markdown，展开结果仍受同一范围限制。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | Context Agent 调用时是 | 提供可信 history_directory；普通服务查询不伪造本轮引用。 |
| _memory_target | object | 是 | 整理任务时是 | 与本轮目标一致，复用现有记忆范围绑定；不能与 history_directory 冲突。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 按关键词找已有进展 | `search_workspace({"query":"Context Layer 项目进展"})` | 默认返回最多 5 个范围内命中。 |
| 自然语言检索 | `search_workspace({"query":"用户对提醒频率有什么要求","limit":3})` | 按已有 BM25/embedding 配置检索，不因自然语言自动联网。 |
| 按标签检索 | `search_workspace({"query":"连接设置","tags":["reme","studio"]})` | 在本轮目录内进一步按标签过滤。 |
| 限定日期范围 | `search_workspace({"query":"项目决定","start_date":"2026-12-01","end_date":"2026-12-09"})` | 只取包含日期范围的匹配内容。 |
| 只给日期下界 | `search_workspace({"query":"发布进展","start_date":"2026-12-08"})` | 日期上界不筛选。 |
| 只给日期上界 | `search_workspace({"query":"历史决定","end_date":"2026-12-08"})` | 日期下界不筛选。 |
| 关闭关联展开 | `search_workspace({"query":"提醒策略","expand_links":false})` | 仅返回直接命中。 |
| 显式设置最低分 | `search_workspace({"query":"提醒策略","min_score":0.01})` | 仅在了解当前分数尺度时使用；默认 0 更适合一般查询。 |
| 没有相关命中 | `search_workspace({"query":"尚不存在的主题"})` | 返回空结果；不能据此认定原文件不存在。 |
| 空白检索 | `search_workspace({"query":""})` | 拒绝空 query。 |
| 试图覆盖搜索目录 | `search_workspace({"query":"项目背景","path":"/"})` | 拒绝未定义路径参数；不扩大系统范围。 |

模型只使用表中非注入参数；当前 Agent 工具 schema 不公开 search_filter、vector_weight、max_search_calls 等内部选项。无 embedding 时可只用 BM25；此工具不搜索互联网。

## 6. manage_reminder

读取最近提醒，按需新增提醒；客户端还可以明确标记已读。Agent 视图只有 read/add。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 否 | 默认 read；枚举 read、add、mark_read。 |
| id | string | 否 | mark_read 时是 | read 可按 ID 读一条；add 不接受 ID。六位小写十六进制 ID 由系统新增时生成，冲突重试。 |
| agent_name | string | 否 | 否 | 公共 read 列表可筛选来源 Agent；Agent 调用取系统身份和可见目标，不自行扩大范围。 |
| offset | integer | 否 | 否 | 仅 read 列表；默认 0，>=0；指定 id 时不传。 |
| limit | integer | 否 | 否 | 仅 read 列表；默认 10，范围 1..100；指定 id 时不传。 |
| priority | string | 否 | add 时是 | P0、P1 或 P2；其他动作不接受。 |
| messages | string | 否 | add 时是 | 一句简洁大白话，非空；只写本轮值得提醒的事。 |
| read | boolean | 否 | 否 | 仅 mark_read；默认 true；false 表示重新标为未读。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | Agent read/add 时是 | 绑定来源、notification_target、最近提醒读取状态与幂等轮次；公共查询/已读操作不需要本轮。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 查看最近 10 条 | `manage_reminder({})` | 合并相同提醒目标下的可见来源，包含已读与未读，不改变已读状态。 |
| 按 ID 查看一条 | `manage_reminder({"action":"read","id":"c35d72"})` | 返回该可见提醒及当前已读状态。 |
| 继续翻页 | `manage_reminder({"action":"read","offset":10,"limit":10})` | 前提：上一页 next_offset=10。 |
| 客户端按来源筛选 | `manage_reminder({"action":"read","agent_name":"auto_project","limit":5})` | 仅筛选调用者可见的来源，不跨授权目标。 |
| 新增普通提醒 | `manage_reminder({"action":"add","priority":"P2","messages":"你关注的 Agent 工具有一项新进展。"})` | 前提：本轮已读最近提醒且确有新价值；新增本轮唯一提醒。 |
| 新增待决策提醒 | `manage_reminder({"action":"add","priority":"P1","messages":"发布方案有两种选择，需要你确认采用哪一种。"})` | 保存需要用户决定的内容。 |
| 新增到时或紧急提醒 | `manage_reminder({"action":"add","priority":"P0","messages":"已到约定时间，请检查本次发布结果。"})` | 前提：约定时间或条件确已满足。 |
| 客户端标记已读 | `manage_reminder({"action":"mark_read","id":"c35d72"})` | 追加 read=true 状态，不改消息正文。 |
| 客户端重新标为未读 | `manage_reminder({"action":"mark_read","id":"c35d72","read":false})` | 追加 read=false 状态。 |
| 同一请求重试新增 | `manage_reminder({"action":"add","priority":"P2","messages":"你关注的 Agent 工具有一项新进展。"})` | 前提：同轮同一幂等请求；复用已生成的消息，不新建第二条。 |
| 未先查最近提醒就新增 | `manage_reminder({"action":"add","priority":"P1","messages":"有一项进展需要你确认。"})` | 前提：本轮没有 read；拒绝新增。 |
| Agent 试图替用户标已读 | `manage_reminder({"action":"mark_read","id":"c35d72"})` | 前提：调用者是 Context Agent；拒绝该动作。 |
| 单条读取混用分页 | `manage_reminder({"action":"read","id":"c35d72","offset":0})` | 拒绝互斥参数组合。 |
| 无有效提醒却提交空正文 | `manage_reminder({"action":"add","priority":"P2","messages":""})` | 拒绝；保持静默时不调用 add。 |

返回列表含 items、total、offset、limit、next_offset；消息含 id、agent_name、created_at、priority、messages、read、read_at。最近 10 条是默认语义去重范围，不保证覆盖全部历史。系统生成时间、ID 与投递状态，不由模型填写。

## 7. manage_todo

唯一待办工具，对应 manage-todo 技能。移除 kind、source_idea 和 Idea 分支；数据位于 project/{name}/todo.jsonl。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 是 | list_project、list、create、get、update、update_progress。 |
| id | string | 否 | get/update/update_progress 时是 | 六位小写十六进制 Todo ID，由系统用 uuid4().hex[:6] 生成并检查冲突；create 不接受。 |
| project | string | 否 | 否 | create 默认 default；list 精确筛选；update 移动项目，省略保留。list_project 不接受此字段。 |
| text | string | 否 | create/update_progress 时是 | create 正文非空；update 传入时也非空；update_progress 修改/删除规则见 progress_id。 |
| status | string | 否 | 否 | pending、in_progress、closed；create 默认 pending，list 不传则含全部状态，update 可关闭或重开。 |
| due_date | string | 否 | 否 | 仅 create/update；YYYY-MM-DD。update 传空字符串清除期限，从存储与返回结果中移除该字段；未传保留。 |
| query | string | 否 | 否 | 仅 list；不区分大小写匹配正文及进展，不传不筛选。 |
| order | string | 否 | 否 | 仅 list；due 或 created，默认 due。due 从早到晚，无期限放后；created 从新到旧，同值按 ID 稳定排序。 |
| offset | integer | 否 | 否 | 仅 list；默认 0，>=0。 |
| limit | integer | 否 | 否 | 仅 list；默认 100，范围 1..100。 |
| progress_id | string | 否 | 否 | 仅 update_progress；不传则追加，系统用 uuid4().hex[:6] 生成进展 ID；传入则修改指定进展，text="" 时删除。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 后台调用时是 | 绑定当前项目与本轮；前台 Chat/公共客户端不需要后台轮次。 |
| _memory_target | object | 是 | 项目后台调用时是 | 绑定当前项目，不能借 Todo 工具修改其他项目。 |
| _todo_permissions | 授权范围 | 是 | 是 | 由当前角色和任务授权派生；后台默认可读、维护未关闭 Todo 的进展及据证据设为 in_progress，其他操作须已有明确授权。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 发现项目 | `manage_todo({"action":"list_project"})` | 返回 items 中的 project、todo_count 及 total，已有空项目也可发现。 |
| 查询全部待办 | `manage_todo({"action":"list"})` | 跨可见项目查询，包含已关闭；默认按期限排序，最多 100 条。 |
| 按项目查询 | `manage_todo({"action":"list","project":"reme"})` | 只查 reme 项目。 |
| 按状态查询 | `manage_todo({"action":"list","status":"in_progress"})` | 只查进行中的条目。 |
| 按正文或进展关键词查询 | `manage_todo({"action":"list","query":"接口验证"})` | 匹配相关条目。 |
| 按期限顺序查询 | `manage_todo({"action":"list","order":"due"})` | 最早期限在前，无期限在后。 |
| 按创建时间查询 | `manage_todo({"action":"list","order":"created"})` | 新创建的在前。 |
| 翻页 | `manage_todo({"action":"list","project":"reme","offset":100,"limit":100})` | 前提：上页 next_offset=100。 |
| 最简创建 | `manage_todo({"action":"create","text":"检查发布结果"})` | 默认归 default，状态 pending，无期限。 |
| 指定项目、状态和期限创建 | `manage_todo({"action":"create","text":"完成接口验证","project":"reme","status":"in_progress","due_date":"2026-12-12"})` | 返回系统生成的 ID 和创建时间。 |
| 补录已完成的事项 | `manage_todo({"action":"create","text":"完成本轮文档核对","project":"reme","status":"closed"})` | 前提：调用者已有创建及关闭授权；创建后仍保存在同一 todo.jsonl。 |
| 读取完整条目 | `manage_todo({"action":"get","id":"a13f90"})` | 返回完整 Todo 及全部进展，不截断后声称完整。 |
| 修改正文 | `manage_todo({"action":"update","id":"a13f90","text":"完成接口与流式输出验证"})` | 其余字段保留。 |
| 移动到其他项目 | `manage_todo({"action":"update","id":"a13f90","project":"release"})` | 事务性移动，保留 ID、时间与进展。 |
| 明确已开工 | `manage_todo({"action":"update","id":"a13f90","status":"in_progress"})` | 后台需有开工证据及 set_in_progress 授权。 |
| 关闭条目 | `manage_todo({"action":"update","id":"a13f90","status":"closed"})` | 前提：已有关闭授权；条目仍保存在同一 todo.jsonl。 |
| 重新打开 | `manage_todo({"action":"update","id":"a13f90","status":"pending"})` | 前提：已有重开授权。 |
| 设置或调整期限 | `manage_todo({"action":"update","id":"a13f90","due_date":"2026-12-15"})` | 更新期限，其余字段保留。 |
| 清除期限 | `manage_todo({"action":"update","id":"a13f90","due_date":""})` | 从存储与返回结果中移除 due_date 字段，不保存 null。 |
| 追加进展 | `manage_todo({"action":"update_progress","id":"a13f90","text":"接口验证已通过，流式输出待核对。"})` | 系统生成六位 progress_id 和 time。 |
| 更正已有进展 | `manage_todo({"action":"update_progress","id":"a13f90","progress_id":"b24e81","text":"接口与流式输出均已通过。"})` | 修改文字，保留该进展原时间。 |
| 删除已有进展 | `manage_todo({"action":"update_progress","id":"a13f90","progress_id":"b24e81","text":""})` | 删除指定进展，其他进展保留。 |
| 修改请求没有任何改动 | `manage_todo({"action":"update","id":"a13f90"})` | 拒绝；至少传 text/project/status/due_date 之一。 |
| 后台越权关闭 | `manage_todo({"action":"update","id":"a13f90","status":"closed"})` | 前提：后台只有默认进展权限；拒绝，按任务需要提出建议。 |
| 使用已删除的 Idea 参数 | `manage_todo({"action":"create","text":"验证方案","source_idea":"d46c63"})` | 拒绝未知参数，不静默忽略。 |
| 把空进展当作追加 | `manage_todo({"action":"update_progress","id":"a13f90","text":""})` | 未给 progress_id，拒绝空进展。 |

list 返回 items、total、offset、limit、next_offset。更新未传字段保持原值；模型参数不接受 null，清除期限和删除进展使用上述空字符串规则。Todo ID 跨项目查重，进展 ID 在所属 Todo 内查重，冲突重新生成；项目名沿用跨平台规范化规则；模型不直接修改 JSONL。

## 8. manage_next_wakeup

仅供当前允许自主继续或循环执行的 interval 任务，决定下一次时间或结束。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 是 | update 或 finish。 |
| sleep_time | integer | 否 | update 时是 | 正整数秒；从本轮成功提交时开始计算，finish 不接受。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _round_context | ContextRound | 是 | 是 | 本轮固定批次、任务快照、round_id、目录和执行策略的可信引用；不向模型暴露此对象。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 五分钟后再检查 | `manage_next_wakeup({"action":"update","sleep_time":300})` | 本轮成功提交后安排下一次，不在当前工具调用里阻塞 sleep。 |
| 延长等待时间 | `manage_next_wakeup({"action":"update","sleep_time":1800})` | 前提：任务仍需跟进且截止时间允许；30 分钟后再执行。 |
| 目标已经完成 | `manage_next_wakeup({"action":"finish"})` | 随本轮成功提交结束跟进。 |
| 确认失败或到期 | `manage_next_wakeup({"action":"finish"})` | 前提：满足 TASK.md 的失败/到期条件，并按要求完成结果说明。 |
| 严格一次性任务申请继续 | `manage_next_wakeup({"action":"update","sleep_time":300})` | 前提：allow_continue=false 且 interval_minutes=null；拒绝。 |
| 事件或 Cron 任务改下一轮 | `manage_next_wakeup({"action":"update","sleep_time":300})` | 前提：agent_type 不是 interval；拒绝，使用管理工具改任务设置。 |
| 传入零秒 | `manage_next_wakeup({"action":"update","sleep_time":0})` | 拒绝，必须为正整数。 |
| 结束时混入时间 | `manage_next_wakeup({"action":"finish","sleep_time":300})` | 拒绝无关参数。 |
| 同轮提交冲突决定 | `manage_next_wakeup({"action":"finish"})` | 前提：本轮已提交不同的 update 决定；拒绝冲突，不覆盖。 |

同一决定的同请求重试复用结果。没有显式决定时，循环沿用默认分钟间隔；一次性成功后完成。失败不会提前结束任务或生效新的时间。

## 9. manage_connector

管理现有采集来源与 CloudEvents SSE 订阅；手动事件投递使用公共 send_inbox。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 是 | list、create、update。 |
| source_id | string | 否 | update 时是 | list/create 返回的稳定来源 ID；可为 preset:... 或 source_加32位十六进制；其他动作不传。 |
| name | string | 否 | create 时是 | list 为忽略大小写的子串过滤；create 为展示名；update 为改名。 |
| url | string | 否 | create 时是 | HTTP(S) SSE URL，内部转为 binding；创建后固定，update 不接受。 |
| runtime_names | string[] | 否 | create 时是 | 非空、忽略大小写不重复；目标 Agent 已存在并接受事件。仅 create 使用。 |
| enabled | boolean | 否 | 否 | 仅 update；false 暂停采集，true 恢复；保留 pending 数据。 |
| output_dict | object | 否 | 否 | 仅 update；输出名到完整接收者数组的局部补丁，未提供输出保留，空接收数组停止该输出的新投递。 |
| `output_dict.<output>` | string[] | 否 | 给出 output_dict 时是 | 键必须来自 list/create 的输出名；每项是完整接收者列表，可为空。remote_client 不在此工具中修改。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 列出全部来源 | `manage_connector({"action":"list"})` | 返回 items，每项含 source_id、状态和 output_dict。 |
| 按名称筛选 | `manage_connector({"action":"list","name":"codex"})` | 匹配当前展示名称。 |
| 创建 SSE 订阅 | `manage_connector({"action":"create","name":"实验进度","url":"https://example.com/events","runtime_names":["experiment_watch"]})` | 前提：接收 Agent 已存在；返回保存结果，连接与实际处理还需核对。 |
| 核对刚创建来源 | `manage_connector({"action":"list","name":"实验进度"})` | 查看 connected、last_error、pending_delivery_count，不把已保存当成已处理。 |
| 调整 Codex 对话接收者 | `manage_connector({"action":"update","source_id":"preset:codex_dialogue_cron","output_dict":{"codex_dialogue":["auto_memory","auto_project"]}})` | 只替换指定输出接收者。 |
| 同时调整多个输出 | `manage_connector({"action":"update","source_id":"preset:codex_dialogue_cron","output_dict":{"codex_dialogue":["auto_memory"],"codex_trace":["auto_dream_procedural"]}})` | 前提：两种输出与接收者均存在。 |
| 只保存不通知 Agent | `manage_connector({"action":"update","source_id":"preset:codex_dialogue_cron","output_dict":{"codex_dialogue":[]}})` | 该输出无新 Agent 投递；是否上传仍由 remote_client 独立决定。 |
| 暂停截图采集 | `manage_connector({"action":"update","source_id":"preset:screen_capture_cron","enabled":false})` | 保留文件、检查点和待投递数据。 |
| 恢复截图采集 | `manage_connector({"action":"update","source_id":"preset:screen_capture_cron","enabled":true})` | 恢复后继续处理已有 pending。 |
| 更改来源展示名 | `manage_connector({"action":"update","source_id":"preset:codex_dialogue_cron","name":"工作对话"})` | 稳定 source_id 不变。 |
| 更新时误用顶层接收者 | `manage_connector({"action":"update","source_id":"preset:codex_dialogue_cron","runtime_names":["auto_memory"]})` | 拒绝；update 使用 output_dict。 |
| 更新固定 URL | `manage_connector({"action":"update","source_id":"source_0123456789abcdef0123456789abcdef","url":"https://example.com/new-events"})` | 拒绝；需要另建来源。 |
| 空更新 | `manage_connector({"action":"update","source_id":"preset:screen_capture_cron"})` | 拒绝，至少修改 name/enabled/output_dict 一项。 |

list 的 output_dict 值含 runtime_names、remote_client 等信息；update 的同名字段只接受输出到接收者列表的补丁。SSE 每条 data 是 CloudEvents 1.0 JSON，沿用 source+id 去重、Last-Event-ID 重连。接收者修改只影响新资料，旧 pending 保持原接收者。

## 10. manage_context_agent

统一管理预设和动态 Context Agent；配置与任务文件仍是持久来源。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 是 | list、create、status、update、delete、query。 |
| agent_name | string | 否 | create/status/update/delete/query 时是 | 稳定 Agent 名，最长 80 字符，使用安全的字母数字下划线或连字符；本工具不能创建或改造 Chat Agent。 |
| name | string | 否 | 否 | 仅 list；按展示/Agent 名子串过滤。 |
| preset | string | 否 | create 时是 | auto_memory、auto_dream、auto_project、auto_research、custom；list 可筛选，创建后不改变。 |
| agent_type | string | 否 | create 时是 | event、time、interval；创建后不改变。 |
| task_description | string | 否 | create 时是 | 非空 TASK.md 正文；update 可修改要求，最长 100000 字符；不在 config.json 复制一份。 |
| initial_overview | string | 否 | 否 | 仅 create；初始化项目/研究/专项任务的 OVERVIEW.md，不覆盖已有文件。 |
| memory_scope | string/null | 否 | 按 preset/技能决定 | 仅 create；personal、procedure、wiki、project、research、task 或 null。预设决定默认范围，consolidate-memory 必须有目标。 |
| enabled | boolean | 否 | 否 | create 默认 true；update 可暂停/恢复，不删除源文件。 |
| schedule | string | 否 | 创建 time 时是 | 有效 Cron 表达式，使用应用时区；time 的 update 可改期，其他类型不接受。 |
| first_delay_minutes | integer | 否 | 否 | 仅 interval create；默认 0，>=0；距离首次执行的分钟数。 |
| interval_minutes | integer/null | 否 | 否 | 仅 interval create/update；正整数为默认循环分钟间隔，null 为一次成功后结束或按需申请继续。 |
| allow_continue | boolean | 否 | 否 | 仅 interval_minutes=null 的 interval；默认 false；true 允许 Agent 申请下一轮。 |
| next_delay_minutes | integer | 否 | 否 | 仅 interval update；>=0，替换尚在等待的下一次时间，0 表示尽快排队，不篡改活动批次。 |
| min_trigger_interval_seconds | number | 否 | 否 | event 的最小触发间隔秒数，默认 0，>=0。 |
| event_trigger | object/null | 否 | 否 | 仅 event；按 QA 轮次数或非空 Inbox 最大等待时间攒批；null 取消该附加攒批策略。 |
| event_trigger.pending_turns_threshold | integer | 否 | 否 | event_trigger 内默认 20，>=0；稳定 completed_turn_ids 计数超过阈值时触发，0 表示有新完成 QA 即可触发。 |
| event_trigger.max_interval_hours | number | 否 | 否 | event_trigger 内默认 6，>0；只有 Inbox 非空时才因等待时长触发。 |
| notify_windows | object[] | 否 | 否 | 默认 09:00-12:00 与 14:00-23:00；[] 不限制展示时间；不改变业务提醒条件。 |
| notify_windows[].start | string | 否 | 给出窗口时是 | HH:MM，应用时区，包含开头分钟。 |
| notify_windows[].end | string | 否 | 给出窗口时是 | HH:MM，不含结束分钟；与 start 相同表示全天，start 晚于 end 表示跨日窗口。 |
| projects | object | 否 | 否 | project 范围 create/update；项目名到来源绝对路径数组的整体映射，默认 {}；空映射停止后续匹配，不删记忆。 |
| `projects.<name>` | string[] | 否 | 给出项目时是 | 规范化项目名和绝对来源路径；按原 working_directory、目录边界与最长路径匹配，路径不要求在服务端存在。 |
| topics | object[] | 否 | 否 | research 范围 create/update；整体替换，默认 []；移除主题不删文件。 |
| topics[].name | string | 否 | 给出主题时是 | 稳定且安全的目录身份。 |
| topics[].description | string | 否 | 给出主题时是 | 一句话研究要求，非空。 |
| topics[].sources | string[] | 否 | 否 | 可选来源限制；未配置表示接受所有来源。 |
| topics[].keywords | string[] | 否 | 否 | 可选关键词任一命中；未配置不做关键词筛选。 |
| skills | string[] | 否 | 否 | create 默认按 preset 绑定；update 整体替换，从下一轮生效。 |
| job_tools | string[] | 否 | 否 | 默认补齐所选技能依赖；显式提供时是完整工具列表，必须包含必要工具且不超出 Manager 允许名单。 |
| todo_permissions | string[] | 否 | 否 | 创建/更新 Todo 授权配置；后台默认 read、update_progress、set_in_progress；不能超出调用者已获授权可委派的范围。 |
| expected_revision | string | 否 | 否 | update 的乐观并发版本，使用 status 返回的原值；冲突时先重读，不自行猜测。 |
| question | string | 否 | query 时是 | 非空追问，最长 100000 字符；只对选中运行查询。 |
| run_id | string | 否 | 否 | 仅 query；使用 status 返回的运行 ID，省略选择当前活动或最近已提交运行。 |
| _agent_name | string | 是 | Agent 调用时是 | 当前调用 Agent，由系统绑定，不能由模型选择其他 Agent。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 列出所有 Context Agent | `manage_context_agent({"action":"list"})` | 包含预设与动态任务的实际状态。 |
| 按预设和名字筛选 | `manage_context_agent({"action":"list","preset":"auto_research","name":"market"})` | 只缩小列表范围。 |
| 查看一个任务 | `manage_context_agent({"action":"status","agent_name":"auto_project"})` | 返回 task_path、实际配置、目标目录、revision、最近运行和错误。 |
| 创建自动记录预设 | `manage_context_agent({"action":"create","agent_name":"work_memory","preset":"auto_memory","agent_type":"event","task_description":"记录与我有关的新进展和决定，有重要变化时提醒。"})` | 按预设绑定 record-memory、hands-up 及其工具。 |
| 创建事件任务 | `manage_context_agent({"action":"create","agent_name":"experiment_watch","preset":"custom","agent_type":"event","task_description":"读取实验事件，记录新进展，失败或完成时提醒。"})` | 保存任务；资料通过 Connector 或 send_inbox 进入。 |
| 创建固定日程 | `manage_context_agent({"action":"create","agent_name":"morning_brief","preset":"custom","agent_type":"time","schedule":"0 8 * * *","task_description":"每天按已提供的材料整理简报，并提醒我查看。"})` | 默认记录与提醒组合，按计划发生时间去重。 |
| 创建严格一次性提醒 | `manage_context_agent({"action":"create","agent_name":"review_once","preset":"custom","agent_type":"interval","first_delay_minutes":30,"interval_minutes":null,"allow_continue":false,"task_description":"到点提醒我检查发布结果。"})` | 30 分钟后执行，成功后结束。 |
| 创建可自主继续的专项任务 | `manage_context_agent({"action":"create","agent_name":"release_watch","preset":"custom","agent_type":"interval","first_delay_minutes":0,"interval_minutes":null,"allow_continue":true,"memory_scope":"task","initial_overview":"# 发布背景\n目标是核对本次发布结果。","skills":["consolidate-memory","hands-up","manage-next-wakeup"],"task_description":"读取本轮提供的发布状态，未完成时申请下次检查；成功、失败或到 18:00 时说明结果并结束。"})` | 初始化任务记忆入口；实际状态来源仍须配置为可读输入。 |
| 创建固定间隔跟进 | `manage_context_agent({"action":"create","agent_name":"build_watch","preset":"custom","agent_type":"interval","interval_minutes":15,"task_description":"检查输入中给出的构建状态，完成或失败时提醒并结束。"})` | 每轮成功后默认等 15 分钟；可临时调整或结束。 |
| 创建 Personal 整理实例 | `manage_context_agent({"action":"create","agent_name":"personal_watch","preset":"auto_dream","agent_type":"event","memory_scope":"personal","task_description":"整理已确认的个人偏好，普通维护保持静默。"})` | 绑定 Personal 目标，不与其他类别混写。 |
| 创建方法整理实例 | `manage_context_agent({"action":"create","agent_name":"procedure_watch","preset":"auto_dream","agent_type":"event","memory_scope":"procedure","task_description":"从输入轨迹整理已验证的方法，保留前提和失败边界。"})` | 目标是 procedure，实际轨迹来源另由 Connector 绑定。 |
| 创建知识整理实例 | `manage_context_agent({"action":"create","agent_name":"wiki_watch","preset":"auto_dream","agent_type":"event","memory_scope":"wiki","task_description":"整理有依据的知识结论，区分事实与推断。"})` | 目标是 wiki，不跨类别写入。 |
| 创建项目整理实例 | `manage_context_agent({"action":"create","agent_name":"project_watch","preset":"auto_project","agent_type":"event","projects":{"reme":["/Users/yuli/workspace/ReMe"]},"task_description":"维护项目概况、主题记忆与已授权的待办进展，有阻塞时提醒。"})` | 默认包含 consolidate-memory、manage-todo、hands-up。 |
| 创建研究实例并显式选择工具 | `manage_context_agent({"action":"create","agent_name":"market_research","preset":"auto_research","agent_type":"event","topics":[{"name":"ai_agents","description":"关注 Agent 工具的重要进展"}],"job_tools":["read_inbox_once","read_task","list_memory","search_workspace","manage_reminder","dashscope_search"],"task_description":"整理输入的新进展，必要时检索来源，有重要变化时提醒。"})` | 前提：dashscope_search 已注册启用、允许且凭证齐备。 |
| 修改任务要求并检测并发 | `manage_context_agent({"action":"update","agent_name":"auto_memory","task_description":"继续记录进展，只在阻塞或需要我决定时提醒。","expected_revision":"rev_12"})` | 前提：status 返回 revision=rev_12；只更新 TASK.md，冲突则报错。 |
| 暂停任务 | `manage_context_agent({"action":"update","agent_name":"auto_memory","enabled":false})` | 停止新的执行，保留输入和上下文文件。 |
| 恢复任务 | `manage_context_agent({"action":"update","agent_name":"auto_memory","enabled":true})` | 按已有 Inbox 与调度状态继续。 |
| 修改 Cron 时间 | `manage_context_agent({"action":"update","agent_name":"morning_brief","schedule":"0 9 * * *"})` | 下一次按应用时区的新计划执行。 |
| 调整默认循环间隔 | `manage_context_agent({"action":"update","agent_name":"build_watch","interval_minutes":5})` | 默认间隔变为 5 分钟，不改活动批次。 |
| 重设尚在等待的下一次时间 | `manage_context_agent({"action":"update","agent_name":"build_watch","next_delay_minutes":0})` | 尽快排队，不在管理工具里直接运行模型。 |
| 允许一次性任务继续 | `manage_context_agent({"action":"update","agent_name":"release_watch","allow_continue":true})` | 前提：该 interval 的 interval_minutes=null。 |
| 限制普通事件触发频率 | `manage_context_agent({"action":"update","agent_name":"auto_memory","min_trigger_interval_seconds":60})` | 普通新输入最多按该最小间隔触发。 |
| 调整攒批条件 | `manage_context_agent({"action":"update","agent_name":"auto_dream_personal","event_trigger":{"pending_turns_threshold":20,"max_interval_hours":6}})` | 按轮次数或非空 Inbox 的等待时长触发。 |
| 取消额外攒批策略 | `manage_context_agent({"action":"update","agent_name":"auto_dream_personal","event_trigger":null})` | 仍遵守基础 event 规则与最小间隔。 |
| 限制提醒展示时段 | `manage_context_agent({"action":"update","agent_name":"auto_memory","notify_windows":[{"start":"14:00","end":"18:00"}]})` | 只调整可展示窗口，不替代 TASK.md 的提醒条件。 |
| 取消展示时间限制 | `manage_context_agent({"action":"update","agent_name":"review_once","notify_windows":[]})` | 约定到时提醒不受窗口推迟。 |
| 更新项目路径映射 | `manage_context_agent({"action":"update","agent_name":"auto_project","projects":{"reme":["/Users/yuli/workspace/ReMe","C:/work/ReMe"]}})` | 整体替换映射；当前批次归属不变。 |
| 暂停全部项目匹配 | `manage_context_agent({"action":"update","agent_name":"auto_project","projects":{}})` | 不再为新事件匹配项目，不删已保存记忆和 Todo。 |
| 更新研究主题与路由条件 | `manage_context_agent({"action":"update","agent_name":"auto_research","topics":[{"name":"ai_agents","description":"关注 Agent 工具的重要进展","sources":["finance_news"],"keywords":["Agent","智能体"]}]})` | 整体替换主题；先筛来源，再判断关键词。 |
| 移除全部研究主题 | `manage_context_agent({"action":"update","agent_name":"auto_research","topics":[]})` | 停止后续研究目标调度，不删除历史文件。 |
| 调整技能和完整工具集 | `manage_context_agent({"action":"update","agent_name":"experiment_watch","skills":["record-memory","hands-up"],"job_tools":["read_inbox_once","read_task","read_recent_memory","search_workspace","manage_reminder"]})` | 从下一轮生效，保留当前轮快照。 |
| 调整后台待办权限 | `manage_context_agent({"action":"update","agent_name":"auto_project","todo_permissions":["read","update_progress","set_in_progress"]})` | 前提：调用者有对应授权；不由任务文字任意扩大权限。 |
| 追问最近运行 | `manage_context_agent({"action":"query","agent_name":"auto_project","question":"最近一轮更新了什么？"})` | 进入只读追问，不继承写入工具。 |
| 追问指定运行 | `manage_context_agent({"action":"query","agent_name":"auto_project","run_id":"run_20261209_001","question":"这一轮为何没有提醒？"})` | 前提：ID 来自 status；只读查询该运行。 |
| 停用并移除任务 | `manage_context_agent({"action":"delete","agent_name":"experiment_watch"})` | 停止接入与执行，保留用户数据。 |
| 更新不可变触发类型 | `manage_context_agent({"action":"update","agent_name":"experiment_watch","agent_type":"time"})` | 拒绝；需要另一种执行方式时新建实例。 |
| 空更新 | `manage_context_agent({"action":"update","agent_name":"auto_memory"})` | 拒绝，必须有可修改字段。 |
| 选择未授权工具 | `manage_context_agent({"action":"update","agent_name":"experiment_watch","job_tools":["unknown_admin_tool"]})` | 拒绝不在允许名单或未注册的工具。 |
| 使用跨日展示窗口 | `manage_context_agent({"action":"update","agent_name":"build_watch","notify_windows":[{"start":"22:00","end":"06:00"}]})` | 允许当日 22:00 至次日 06:00 的展示。 |
| 使用全天展示窗口 | `manage_context_agent({"action":"update","agent_name":"build_watch","notify_windows":[{"start":"09:00","end":"09:00"}]})` | 相同开闭时间表示全天。 |
| 检测到并发修改 | `manage_context_agent({"action":"update","agent_name":"auto_memory","task_description":"继续记录，只提醒阻塞事项。","expected_revision":"rev_11"})` | 前提：实际 revision 已变为 rev_12；返回冲突，先 status 重读。 |
| 显式工具集缺少技能依赖 | `manage_context_agent({"action":"update","agent_name":"experiment_watch","skills":["record-memory","hands-up"],"job_tools":["manage_reminder"]})` | 拒绝遗漏 read_inbox_once、read_task 等必要工具。 |

项目/主题映射和列表字段按整体替换；未传保留。TASK.md 与初始化模板分开，更新模板不覆盖已有用户要求。agent_wrapper、sandbox、模型凭证等是配置，不作为此工具的可修改参数。

## 11. list_locations

现有 location_list 改为 list_locations；只读取已保存的位置，不触发设备采样。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| offset | integer | 否 | 否 | 默认 0，>=0。 |
| limit | integer | 否 | 否 | 默认 5，范围 1..100。 |
| device_id | string/null | 否 | 否 | 可选 UUID，筛选设备；未传或 null 查询可见设备。 |
| snapshot | string/null | 否 | 否 | 可选分页快照；非空值长度 1..240。继续分页使用上次返回的原值。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 读取最近位置 | `list_locations({})` | 返回最近 5 条，按采样时间从新到旧。 |
| 只查一个设备 | `list_locations({"device_id":"01234567-89ab-4cde-8fab-0123456789ab"})` | 只筛选已保存的设备记录。 |
| 减少返回条数 | `list_locations({"limit":1})` | 读取最近一条，不能据此声称设备正处于该位置。 |
| 继续同一快照分页 | `list_locations({"offset":5,"limit":5,"snapshot":"snapshot_1"})` | 前提：上页返回对应 next_offset 和 snapshot；不自行编造快照。 |
| 尚无位置记录 | `list_locations({})` | 返回空列表，不猜测位置。 |
| 位置组件未配置或不可用 | `list_locations({})` | 明确返回位置历史不可用。 |
| 快照失效 | `list_locations({"offset":5,"snapshot":"expired_snapshot"})` | 返回 snapshot_invalid，重新读取首页。 |
| 无效设备 ID | `list_locations({"device_id":"not-a-uuid"})` | 拒绝非法 UUID。 |

根据 captured_at、accuracy_m 说明时间与精度；复用 steps/location/list.py 和现有 location 组件，不在 proactive 下重复实现。

## 12. submit_notice

现有 submit_chat_reply 改名为 submit_notice，保持发送/静默语义，仅 Chat 通知临时分支可用。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| action | string | 否 | 是 | send 或 skip。 |
| content | string | 否 | send 时是 | 非空消息，最长 100000 字符；skip 不接受此字段。 |
| _agent_name | string | 是 | 是 | 系统绑定的 Chat Agent 身份；前台普通对话不能借此提交后台通知。 |
| _inbox_turn | string | 是 | 是 | 当前通知批次的有效能力标识，由系统绑定，模型不能选择或伪造。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 发送本批通知 | `submit_notice({"action":"send","content":"接口验证已通过，还有一项发布选择需要你确认。"})` | 提交本批最终 Chat 消息并完成对应队列处理。 |
| 本批保持静默 | `submit_notice({"action":"skip"})` | 提交静默决定，消费本批；不写用户已读状态。 |
| 同一决定的请求重试 | `submit_notice({"action":"send","content":"接口验证已通过，还有一项发布选择需要你确认。"})` | 前提：相同有效批次与相同内容；复用结果，不重复发送。 |
| 同一批次提交冲突决定 | `submit_notice({"action":"skip"})` | 前提：该批已提交不同 send 内容；拒绝冲突。 |
| send 缺少正文 | `submit_notice({"action":"send"})` | 拒绝。 |
| skip 仍携带正文 | `submit_notice({"action":"skip","content":"不用提醒"})` | 拒绝无关字段；静默不需要正文。 |
| 普通前台或已过期通知分支调用 | `submit_notice({"action":"skip"})` | 缺少有效 _inbox_turn 或身份不符时拒绝。 |

manage_reminder 产生后台提醒；submit_notice 提交 Chat 侧最终发送/静默决定，两者不合并。要求直接发送的通知可沿用无需模型判断的路径，但仍通过同一可靠提交能力。

## 13. dashscope_search

可选的 ReMe 联网检索工具，名称保持不变；复用现有 Step，须在 proactive.yaml 显式注册、启用和绑定。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| query | string | 否 | 是 | 非空检索语句；没有单独的站点、时间或数量参数，这些偏好可写入语句，但不保证上游严格执行。 |
| api_key | string | 是（Step 配置/环境） | 是 | 从配置或 DASHSCOPE_API_KEY 取得；不是模型参数，不在例子中填写凭证。 |
| model | string | 是（Step 配置） | 否 | 默认 qwen3.8-flash，沿用现有实现的配置值。 |
| search_strategy | string | 是（Step 配置） | 否 | 默认 turbo；不由模型在本次调用中修改。 |
| timeout | number | 是（Step 配置） | 否 | 默认 60 秒，本次调用超时。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 一般联网检索 | `dashscope_search({"query":"Agent 工具框架的重要新进展"})` | 返回原始 search_info 来源与独立生成的 content。 |
| 表达来源与时间偏好 | `dashscope_search({"query":"查找财联社近一天关于 AI 芯片的报道，优先给原文来源"})` | 偏好只是 query 内容，不保证拿到完整网页或全部来源。 |
| 已有材料不足时补充检索 | `dashscope_search({"query":"核对这项 Agent 功能的官方说明和适用条件"})` | 结合真实来源更新研究，不能把生成文字当原文。 |
| 没有配置凭证 | `dashscope_search({"query":"Agent 工具框架的新进展"})` | 返回缺少 DASHSCOPE_API_KEY 的错误，不声称联网成功。 |
| 空白 query | `dashscope_search({"query":""})` | 拒绝。 |
| 上游超时或报错 | `dashscope_search({"query":"核对 Agent 工具的官方发布说明"})` | 返回明确失败，不能伪造结果。 |

当前定义在 reme/config/default.yaml，实现在 steps/common/dashscope_search.py。原始搜索结果不保证含正文或摘要；完整原文不足时如实说明。默认/可选绑定见 [config.md](./config.md)。

## 14. 公共调用入口

这些门面由用户、CLI 或脚本调用，不默认出现在 Agent 的 job_tools 中。先在一终端运行 `reme start config=proactive`，再从另一终端调用相应 Job。

### A. send_inbox

公共事件投递入口，不默认绑定给模型；表中示例表示公共请求体。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| runtime_names | string[] | 否 | 是 | 非空、忽略大小写不重复，目标已存在且接受 event。 |
| events | object[] | 否 | 是 | 至少一个现有 Event，字段完整列于下方。 |
| events[].id | string | 否 | 否 | 稳定事件 ID，1..128 字符；首次可由系统生成，重试必须复用已返回身份和相同内容。 |
| events[].event_ts | string | 否 | 是 | 带时区的 ISO 8601 事件时间。 |
| events[].source | string | 否 | 是 | 非空来源；time 保留给框架调度器。 |
| events[].description | string | 否 | 是 | 事件描述，不代替附件正文。 |
| events[].paths | string[] | 否 | 否 | 默认 []；规范化的工作区相对路径，不接受 ~、绝对路径、反斜杠或越界。 |
| events[].completed_turn_ids | string[] | 否 | 否 | 默认 []；稳定已完成 QA 轮次身份，非空项最长 256 字符，用于攒批计数。 |
| events[].metadata | object | 否 | 否 | 默认 {}；来源附加信息。 |
| events[].metadata.working_directory | string | 否 | 否 | 项目路由需要时提供原来源绝对 cwd；不是资源保存路径。 |
| events[].metadata.topic_name | string | 否 | 否 | 显式投递研究主题时提供已配置 name；不能指向未授权主题。 |
| request_id | string | 否 | 否 | 调用方稳定请求身份，用于同请求重试；不替代各事件 ID。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 投递一条实验事件 | `send_inbox({"runtime_names":["experiment_watch"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"]}]})` | 返回逐目标 accepted/deliveries、errors、rejected。 |
| 投递一批事件 | `send_inbox({"runtime_names":["experiment_watch"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"]},{"id":"experiment_002","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验已经完成","paths":["resource/experiment/2026-12-09/result.md"]}]})` | 同一次提交多条，目标按持久队列处理。 |
| 投递项目对话 | `send_inbox({"runtime_names":["auto_project"],"events":[{"id":"dialogue_001","event_ts":"2026-12-09T10:00:00+08:00","source":"custom_dialogue","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"],"completed_turn_ids":["qa_001"],"metadata":{"working_directory":"/Users/yuli/workspace/ReMe"}}]})` | 按原工作目录匹配项目。 |
| 显式投递研究主题 | `send_inbox({"runtime_names":["auto_research"],"events":[{"id":"research_001","event_ts":"2026-12-09T10:00:00+08:00","source":"custom_research","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"],"metadata":{"topic_name":"ai_agents"}}]})` | 前提：主题已配置且调用者可见。 |
| 同一请求重试 | `send_inbox({"runtime_names":["experiment_watch"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"]}],"request_id":"request_001"})` | 前提：原请求使用同一 request_id 和事件内容；不新增重复事件。 |
| 投给多个目标且部分失败 | `send_inbox({"runtime_names":["experiment_watch","missing_agent"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"]}]})` | 分别报告结果，只对失败目标重试原事件。 |
| 试图伪造时间触发 | `send_inbox({"runtime_names":["experiment_watch"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"time","description":"实验出现新进展","paths":["resource/experiment/2026-12-09/result.md"]}]})` | 拒绝保留来源。 |
| 引用越界文件 | `send_inbox({"runtime_names":["experiment_watch"],"events":[{"id":"experiment_001","event_ts":"2026-12-09T10:00:00+08:00","source":"experiment_log","description":"实验出现新进展","paths":["../private.txt"]}]})` | 拒绝，不入队。 |

先保存或上传资料再投递事件。系统注入普通调用者的工作区授权，外部调用不能提交 _round_context 等内部字段。

### B. read_inbox

公共只读诊断入口，不等于 Agent 本轮的 read_inbox_once。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| agent_name | string | 否 | 是 | 要查看的可见 Context Agent。 |
| offset | integer | 否 | 否 | 默认 0，>=0。 |
| limit | integer | 否 | 否 | 默认 100，范围 1..100。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 查看任务输入 | `read_inbox({"agent_name":"auto_memory"})` | 返回队列状态与事件；不 claim、不 ack。 |
| 查看下一页 | `read_inbox({"agent_name":"auto_memory","offset":100,"limit":100})` | 前提：上页返回 next_offset=100。 |
| 减少诊断输出 | `read_inbox({"agent_name":"auto_project","limit":5})` | 只返回 5 条诊断记录，不限制真正执行批次。 |
| 任务不存在 | `read_inbox({"agent_name":"missing_agent"})` | 明确失败，不创建任务或空队列。 |

查看不改变消费状态，也不保证加载全部附件正文；完整执行输入只由 read_inbox_once 提供。

### C. send_reminder

用户或脚本明确发提醒的公共门面，复用 ReminderStore 和投递路径，不默认绑定给模型。

**参数表**

| 参数 | 类型 | 系统注入 | 必填 | 含义与默认值 |
| --- | --- | --- | --- | --- |
| agent_name | string | 否 | 是 | 已存在且调用者可操作的来源 Agent，目标由其配置确定。 |
| priority | string | 否 | 是 | P0、P1 或 P2。 |
| messages | string | 否 | 是 | 非空简洁提醒。 |
| request_id | string | 否 | 否 | 稳定请求 ID；同请求同内容复用结果，不同内容冲突报错。 |
| _allowed_paths | string[] | 是 | 否 | 本次调用的路径限制；缺省仍遵守工作区和工具自身范围，非法限制失败关闭。 |

**场景与例子**

| 场景 | 完整请求例子 | 结果或前置条件 |
| --- | --- | --- |
| 显式发送普通提醒 | `send_reminder({"agent_name":"auto_project","priority":"P2","messages":"项目日报已生成，可以查看。"})` | 保存提醒并进入投递路径；不等于用户已读。 |
| 显式发送到时提醒 | `send_reminder({"agent_name":"review_once","priority":"P0","messages":"已到约定时间，请检查发布结果。"})` | 前提：已有对应任务与发送授权。 |
| 脚本重试同一提醒 | `send_reminder({"agent_name":"auto_project","priority":"P2","messages":"项目日报已生成，可以查看。","request_id":"reminder_request_001"})` | 复用请求结果，避免重复提醒。 |
| 同一请求键却变更内容 | `send_reminder({"agent_name":"auto_project","priority":"P2","messages":"项目日报有第二版。","request_id":"reminder_request_001"})` | 前提：该键已用于不同正文；返回冲突。 |
| 空正文 | `send_reminder({"agent_name":"auto_project","priority":"P2","messages":""})` | 拒绝，不创建空消息。 |

这是明确发送命令，调用者负责内容，不要求脚本先执行模型路径的最近提醒判断；不能伪造后台轮次。

### 四个预设命令门面

auto_memory、auto_dream、auto_project、auto_research 转发到 manage_context_agent，复用第 10 节参数及动作规则，不另定义一套工具。门面注入固定 agent_name/preset；auto_dream 的 memory_scope 用于选择类别实例，不作为 status/query 的可修改字段。

| 公共门面 | 示例 |
| --- | --- |
| auto_memory | `reme auto_memory action=status` |
| auto_dream | `reme auto_dream action=status memory_scope=personal` |
| auto_project | `reme auto_project action=status` |
| auto_research | `reme auto_research action=update topics='[{"name":"ai_agents","description":"关注 Agent 工具的新进展"}]'` |

## 15. 每类 Agent 的 ReMe 工具绑定

| Agent / 执行场景 | job_tools |
| --- | --- |
| Remy 普通前台 Chat | manage_context_agent、manage_connector、manage_todo、list_locations |
| auto_memory | read_inbox_once、read_task、read_recent_memory、search_workspace、manage_reminder |
| auto_dream_personal / procedural / wiki | read_inbox_once、read_task、list_memory、search_workspace、manage_reminder |
| auto_project | read_inbox_once、read_task、list_memory、search_workspace、manage_todo、manage_reminder |
| auto_research | 主题整理工具；显式启用 ReMe 联网检索后增加 dashscope_search |
| 自定义 time / 严格一次性任务 | 按所选记录或整理技能取对应工具，不增加 manage_next_wakeup |
| 自主继续或循环 interval 任务 | 在所选工具集上追加 manage_next_wakeup |
| Chat 通知临时分支 | 仅 submit_notice，不继承前台管理工具 |
| 某一运行的只读追问分支 | job_tools=[]，不继承写入和控制工具 |

私有 Job 及动态绑定仍须校验调用身份和当前轮次；只在允许名单里出现不代表可以跨轮调用。完整 Component/Step 分工见 [code.md](./code.md)，配置见 [config.md](./config.md)。

## 16. 当前工具去向与清单边界

| 当前 Agent 工具 | 目标处理 |
| --- | --- |
| manage_proactive_runtime | manage_context_agent |
| manage_projects | 并入 manage_context_agent 的 projects 管理 |
| manage_notebook | manage_todo，移除 Idea 与 Notebook 包装层 |
| manage_connector | 保留管理能力，send 动作迁入公共 send_inbox |
| list_memory、search_workspace | 保留并限定运行时目录 |
| submit_summary | 合入 manage_reminder(action=add) |
| control_proactive_runtime | manage_next_wakeup |
| check_markdown | 删除工具和自动绑定，保留必要内部约束 |
| location_list | list_locations |
| submit_chat_reply | submit_notice，保留 send/skip 语义 |

list_workspace、load_file、save_file、read_image、list_tags、list_tag_files、get_client_info 等主要供 Studio/客户端使用，当前不默认绑定给 Agent。ask_agent、会话订阅、位置上报、ASR/TTS 也不自动变成模型工具。run_context_agent、process_chat_notifications、调度与采集 Job 由 workflow 调用。

技能里的“读、写、编辑文件”不表示已注册了同名 ReMe 工具；本文不新增另一套文件工具。
