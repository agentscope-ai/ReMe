# Workspace：文件是上下文的持久来源

## 1. 目标目录

下面是目标布局示例，不表示所有文件会在空工作区启动时立即出现。根目录来自 workspace_dir，各子目录使用实际配置；这里只展示相关部分。

```text
{workspace_dir}/
├── resource/                         # Connector 保存的原始材料，可按策略清理
│   ├── codex_dialogue/...
│   ├── claude_code_dialogue/...
│   ├── screenshot/...
│   └── finance_news/...
├── daily/
│   └── 2026-12-09/
│       └── auto_memory_153000.md     # 本轮新事实；不再承载提醒状态
├── digest/
│   ├── personal/*.md
│   ├── procedure/*.md
│   └── wiki/*.md
├── project/
│   └── reme/
│       ├── OVERVIEW.md               # 项目概况与主题入口
│       ├── context_layer.md          # 一个已积累起来的主题
│       └── todo.jsonl                # 本项目全部 Todo，含已关闭
├── research/                         # 新增 research_dir，工作区相对路径
│   └── ai_agents/
│       ├── OVERVIEW.md
│       └── tool_ecosystem.md
├── reme_agents/
│   ├── Remy/                        # 现有 Chat 会话与通知状态
│   └── release_watch/
│       ├── config.json               # 实际 Agent 设置，不复制 TASK 正文
│       ├── TASK.md                   # 用户要求
│       ├── sessions.jsonl            # 已有模型会话引用
│       ├── skills/                   # 自定义技能与本轮动态渲染文件
│       ├── inbox/                    # 已有事件、消费凭据与冻结批次
│       ├── outbox/                   # 已有投递进度与恢复状态
│       ├── reminder/
│       │   ├── messages.jsonl        # 提醒正文，追加写
│       │   └── status.jsonl          # 已读状态变化，追加写
│       └── memory/                   # 专项任务按需创建
│           ├── OVERVIEW.md
│           └── release_status.md
└── metadata/                        # 索引、采集检查点与其他应用状态
```

auto_memory、auto_dream_personal、auto_project、auto_research 等实例也有各自的 reme_agents/{name} 目录和 reminder 文件。普通项目或研究 Agent 的记忆在 project/research 目录；只有专项任务使用 Agent 自己的 memory 子目录。

Inbox、Outbox 的具体内部文件沿用现有存储实现，不为了画目录树另设计第二套队列格式。提醒正文与消费凭据、投递状态有不同责任，不能混放后靠同一个 read 字段解释全部状态。

## 2. 读写归属

| 文件或目录 | 谁负责写 | 持久语义 |
| --- | --- | --- |
| resource | Connector | 原始材料；需要长期保留的证据摘要提炼到记忆文件 |
| daily | record-memory | 已发生的新事实与进展；原记录保留必要时间和来源 |
| digest | consolidate-memory | 当前仍然有效的个人、方法与知识记忆 |
| project / research 的 Markdown | 对应目标的 consolidate-memory | 概况和主题正文，用户可直接编辑 |
| project/{name}/todo.jsonl | manage_todo | 全部 Todo 的当前状态；模型不直接手改 JSONL |
| TASK.md | 用户或 manage_context_agent | 任务要求的唯一持久正文 |
| config.json | 管理工具 | 实际配置、路径映射、研究主题与授权 |
| reminder/messages.jsonl | ReminderStore | 已提交提醒的不可变正文 |
| reminder/status.jsonl | ReminderStore，响应客户端明确操作 | 消息的已读与未读变化 |
| Inbox / Outbox 凭据 | Runtime 与队列组件 | 消费、提交、投递和恢复依据，不能从正文凭空重建 |
| 索引、图谱、搜索缓存 | 现有索引组件 | 从源文件重建，不能成为唯一事实来源 |

本轮附件快照是临时准备数据，不是另一份用户长期记忆；批次完成且不存在恢复需要时可以释放。未消费或待投递材料必须有保留引用，清理任务不能把它们先删掉。

技能源位于仓库 YAML 模板中；运行时继续按 `{reme_agent_dir}/{name}/skills/.generated/{skill}/SKILL.md` 渲染并回收，用户自定义技能放在 skills/{skill}/SKILL.md。清理生成文件时保留已被用户修改的内容。

## 3. Markdown 格式

### Daily 记录

```markdown
# Context Layer 方案进展

2026-12-09，确定将记录、整理和提醒拆开，分别由独立技能处理。

来源：本次方案讨论。代码尚未实施。
```

记录可以使用必要的来源元数据，但不再要求 reminder_priority、reminder_message，也不保存 delivered_at、read_at 或 chat_message_ids。没有值得保留的新信息时不强制创建空文件。

`record_path` 由框架根据应用时区与 Agent 生成，继续沿用当前 daily/YYYY-MM-DD/{agent}_HHMMSS.md 的方式并处理文件名冲突。已提交记录通过消费凭据识别，read_recent_memory 不把失败遗留的草稿算成正式历史。

### 主题记忆

```markdown
---
name: context_layer
description: ReMe 上下文层的职责、主要约定和当前进展。
---

# Context Layer

已确认的决定、适用范围和必要证据摘要。
```

OVERVIEW.md 使用普通 Markdown，说明项目或主题背景并链接子主题。文件可以从简短内容逐步完善，不要求固定章节，不编造缺失背景。

普通 Markdown 不需要单独运行格式检查。主题的 name、description 和文件名约定仍由 list_memory 及提交过程复用现有解析函数处理；正文内容由 Agent 回读核对，文件操作继续保留路径安全和版本保护。

主题间的本地链接相对于当前 Markdown 文件，便于移动整个工作区。原始材料可能按保留策略清理，不把 resource 临时路径作为唯一证据；保留来源类型、原始时间、会话或轮次标识及必要摘要，外部原文保留 URL。

## 4. Todo：每行一个完整当前对象

目标文件固定为 `{project_dir}/{name}/todo.jsonl`。文件是一份当前状态快照，不是无限追加同一条 Todo 的事件日志；每个 ID 只有一行，已关闭仍留在其中。

```jsonl
{"id":"a13f90","text":"完成 Context Layer 方案评审","status":"in_progress","due_date":"2026-12-12","created_at":"2026-12-09T15:30:00+08:00","progress":[{"id":"b24e81","text":"已完成技能与工具协议梳理","time":"2026-12-09T16:00:00+08:00"}]}
```

project 由所在目录确定，API 返回对象时补上规范化 project，避免文件内容与目录身份矛盾。没有期限时，存储与 API 返回对象都省略 due_date 字段；API 的 update(due_date="") 删除该字段，不保存 null。

创建时间由服务生成。进展 time 追加时生成，修改时保留；删除进展通过 progress_id 定位，并明确传 text=""。Todo 和进展 ID 均由 uuid4().hex[:6] 生成；Todo ID 跨项目查重，进展 ID 在所属 Todo 内查重，冲突重新生成。

更新时持锁读取，校验版本，写临时文件后原子替换；同项目更新不能覆盖用户的并发编辑。跨项目移动保留 ID、创建时间和进展，复用现有多文件事务与恢复机制，不能先从旧文件删除再尝试写新文件。

当前 todos.json、todos_archive.jsonl 到 todo.jsonl 的实际切换只处理 Todo，合并同一项目活跃与已关闭条目，校验 ID 并只保留目标 Todo 字段。目标布局不包含 Idea 文件和 source_idea 关联，不再读取、写入或归档 Idea，也不自动把历史想法转换成待办。本次仅更新方案，不操作现有用户数据。

## 5. Reminder：消息和已读状态分开

路径严格使用 `{reme_agent_dir}/{name}/reminder/messages.jsonl` 与同目录 status.jsonl。name 是产生提醒的 Context Agent，不是提醒接收者。

messages.jsonl 示例：

```jsonl
{"id":"c35d72","created_at":"2026-12-09T16:10:00+08:00","target_agent":"Remy","priority":"P1","messages":"Context Layer 方案已整理好，需要你确认工具的职责划分。","round_id":"e8076e3d905d452b8df518ba81f9ae82","record_path":"daily/2026-12-09/auto_memory_153000.md"}
```

record_path 可为空，因为提醒不必依赖 daily。完整 round_id 是内部幂等关联，不是展示用短 ID；计划任务还在消费凭据中关联 scheduled_at，不能把同一轮重试当作新的提醒。

status.jsonl 示例：

```jsonl
{"id":"c35d72","read":true,"changed_at":"2026-12-09T16:12:00+08:00"}
```

状态按同一消息 ID 的最后一条有效记录归并；没有状态记录视为未读。读取列表不会自动追加状态，标记未读可以追加 read=false。未知 ID 或格式损坏必须报错，不能默认为用户已经读过。

消息正文追加后不修改。投递与 Chat 处理状态继续由 Outbox/通知队列维护，不把它们写成 read=true；只有用户客户端明确确认才更新已读。

同一 target_agent 的最近提醒可跨来源 Agent 聚合查询，包含已读和未读。六位 ID 在工作区提醒命名空间中唯一；加速索引可保存在 metadata 下，必须可从 messages/status 文件重建。

待提交提醒先存在本轮提交意图中。消费凭据落盘后再发布正式消息；若发布或投递期间退出，恢复时使用同一 ID 补齐，不重新生成。消息先于状态追加，并按关联凭据验证重复写入。

## 6. 目录安全与保留

所有应用目录配置为工作区相对路径，ApplicationConfig 规范化工作区为绝对路径。新增 research_dir 沿用现有目录校验，拒绝 home-relative、越界路径和无效的 allowed_paths。

project、topic、agent 的名称先规范化和校验，再拼路径；保留当前跨平台目录名限制。来源项目路径可以是远端绝对路径，它只是路由信息，不能因此绕过工作区读写边界。

删除任务、取消订阅、移除研究主题或清空项目映射，都不等于删除其记忆和提醒。真正的数据删除由明确的用户操作触发。清理索引可以重建；消费凭据、投递状态、用户已读状态和 Todo 进展不能当作普通缓存清空。

本次只写重构方案，不移动当前用户工作区，不创建这些示例数据。实际实施时将布局切换与服务运行分开处理，保留源文件并核对条目数量、身份和关联，禁止启动时自动删除旧文件。
