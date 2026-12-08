# Auto Project 与统一记忆整理设计

## 1. 目标和范围

新增一个独立的 `auto_project` Proactive Runtime，持续维护多个项目的长期文件记忆。
它接收 Connector 显式投递的事件，按事件的原始工作目录确定项目归属，为本轮有相关事件的项目逐个创建独立 Agent 会话。
各项目的文件保存在 `{project_dir}/{project_name}/`；默认 `project_dir=project`。

Auto Project 与 Personal、Procedural、Wiki Dream 共用 `memory-dream` Skill、记忆目录列表、模型执行、Markdown 检查和提醒流程。
项目维护不绑定 Notebook，不创建或修改 Todo、Idea，不引入审批队列。
现有 Notebook 独立运行，其项目文件与本次维护的 Markdown 可以共存。

这是直接采用新契约的实现，不保留旧工具别名、旧参数解释、双写或迁移代码。

## 2. 已确认的设计决定

1. 只有一个 `auto_project` Runtime，不为每个项目创建 Runtime、Inbox 或定时任务。
2. 项目映射为 `dict[str, list[str]]`，默认 `{}`，随 Runtime 配置持久化。
3. 使用来源机器的绝对路径做目录边界匹配：根目录及其子目录都匹配，相似字符串前缀不匹配。
4. 一个 cwd 命中多个根目录时，最长根目录优先；同一个规范化根目录不能属于两个项目。
5. 所有来源使用同一条路径规则；无路径、无效路径或没有归属的事件跳过，不交给模型猜测。
6. 不维护独立的 `project-memory` Skill。项目要求写在 `auto_project.initial_task`；通用方法写在 `memory-dream`。
7. 代码仅在缺失时创建空的 `PROJECT.md`；主题文件按需创建。已有用户文件不被初始化覆盖。
8. Remy 使用 `manage-projects` Skill 配置项目长期记忆，`manage_projects` Job 管理项目路径映射。

## 3. 配置与持久化

### 3.1 Runtime 配置

```yaml
components:
  agent_runtime:
    auto_project:
      backend: proactive
      agent_type: event
      memory_scope: project
      projects: {}
      skills: [memory-dream]
      job_tools: [list_memory, search_workspace, submit_summary]
      max_batch_events: 30
      event_trigger: {pending_turns_threshold: 20, max_interval_hours: 6}
      initial_task: |
        根据本轮相关事件，维护当前项目的长期记忆。

        PROJECT.md 是项目的整体介绍和记忆入口，用来说明项目是什么、
        有哪些重要背景、约束和已确认的决定，并链接相关主题文档。

        每轮先阅读 PROJECT.md。它初始可以为空，根据有依据的新信息
        逐步完善，不编造缺失背景，不要求一次写完整，也不规定固定章节。

        简短的信息可以直接写入 PROJECT.md；某个话题积累较多内容时，
        整理到独立主题文档，并在 PROJECT.md 中保留必要概述和链接。
        已有信息原地更新，没有有价值的新信息时无需修改。
```

`memory_scope` 为不可变的执行绑定，可取 `personal`、`procedure`、`wiki`、`project` 或 `null`。
前三项分别绑定 `digest_dir` 下的对应目录；`project` 根据项目映射生成多个维护目标；`null` 为普通后台任务。
记忆任务要求使用 `memory-dream`，并由 schema 自动绑定 `check_markdown`。
`projects` 是可修改设置，只能在 `memory_scope=project` 的事件型任务中配置非空映射。
不再由模型可见的 `_digest_bucket` 决定记忆目录。

配置示例：

```yaml
projects:
  reme:
    - /Users/yuli/workspace/ReMe
    - /Users/yuli/workspace/ReMe2
  mobile:
    - /Users/yuli/workspace/ReMe/reme_studio/mobile
```

### 3.2 唯一持久化来源

沿用 `reme_agents/auto_project/config.json`，不增加另一份全局项目注册表。
YAML 是首次初始化的种子；之后的配置读取和 Remy 修改都使用该文件。
启动时不能用 YAML 默认的 `{}` 清空持久化映射。损坏的配置显式报错，不能退回空映射后继续运行。

映射通过现有 Manager 的锁和 Registry 的验证、原子文件替换写入。
管理工具在同一把锁内读取并修改单个项目，避免两个项目的并发更新互相覆盖。
同名项目只替换自己的路径列表；列表顺序稳定，重复路径去重。
项目名称复用共享安全文件名校验，支持中文，限制为单个目录名，并拒绝大小写冲突。

### 3.3 工作区布局

```text
<workspace>/
├── reme_agents/auto_project/
│   ├── config.json
│   ├── TASK.md
│   ├── event_batch.json
│   ├── sessions.jsonl
│   ├── inbox/
│   └── outbox/
└── project/
    ├── reme/
    │   ├── PROJECT.md
    │   ├── architecture.md
    │   └── release.md
    └── mobile/
        ├── PROJECT.md
        └── voice_input.md
```

删除映射停止后续归属，不删除项目目录、记忆或历史。
路径只是事件归属条件，不授予访问该源代码目录的权限。

## 4. 路径和事件契约

### 4.1 使用原始 cwd

项目归属使用 `event.metadata.working_directory`。
`event.paths` 仍然只表示当前 ReMe 工作区内的资源文件，不能用于项目归属。
HTTP 上传保留原始 cwd，不把它替换为服务器的资源保存目录。

Codex/CC 的对话采集按原始 cwd 分片，每个事件引用一个 cwd 的 Markdown 和关联图片。
事件带有该分片自己的完成轮次，不能把其他 cwd 的轮次计入本项目。
资源包可以共享 manifest 和图片存储，但事件只暴露自己对应的正文与图片引用。
分片在冻结资源批次前参与字节预算，事件过大时不能留下不可投递的已提交采集结果。

统一匹配函数不检查 source 名称。因此其他 Connector 只要提供相同的 cwd 契约也可以接入；
截图、财经等没有 cwd 的事件自然跳过。Connector 的 `runtime_names` 继续显式决定接收方，
`remote_client` 独立决定上传，不增加隐式全局广播。

### 4.2 规范化和匹配

- 接受 POSIX 绝对路径、Windows 盘符绝对路径和 UNC 绝对路径；拒绝相对路径和 `~`。
- 使用路径所属语法规范化分隔符、`.`、`..` 和末尾分隔符；不访问来源机器文件系统，不解析符号链接。
- POSIX 路径区分大小写；Windows 路径按 Windows 语义比较。
- 根目录相等或 cwd 为其目录后代时命中，按路径组件比较，不能使用关键词包含或裸字符串前缀。
- 同一个项目可以有多个根目录。嵌套根目录按组件深度选择最长者。
- 根目录 `/work/ReMe` 匹配 `/work/ReMe/tests`，不匹配 `/work/ReMe2`。
- 同一规范化根目录分配给两个项目时配置失败；空映射或空路径列表不接收任何目录。
- 接收前过滤无关输入，避免其占用项目触发轮次；跳过不作为投递失败重试。

## 5. 分组、执行和恢复

### 5.1 冻结输入归属

事件触发时读取当前映射，将本轮选中的事件和项目归属一起持久化到现有 `event_batch.json`。
所有事件恰好属于一个项目或被明确跳过。修改映射影响尚未冻结的输入；已冻结批次保持归属，
不能在失败或重启后换成另一个项目。
尚未处理但因配置变更不再匹配的输入由框架确认跳过，不启动模型、不产生提醒。
新增映射不会重放已经跳过或已处理的历史事件。

### 5.2 每项目独立提交

在 Runtime 的执行锁下顺序处理各项目；每个项目创建全新的会话，不共享另一个项目的对话上下文。
每次只领取该项目的事件，沿用 Inbox 的 claim、ACK、NACK 和成功回执。
单次事件数遵循 `max_batch_events`，超出部分继续分批处理。
普通项目错误保留该项目输入，本轮继续尝试其他项目，最后统一报告失败并遵循现有重试退避。
成功项目不会因其他项目失败而重新执行。取消或整体超时仍结束本轮执行；
资源清理继续保留尚未处理或需要恢复的输入。

每份回执保留项目名、事件 ID、会话 ID、变更文件、校验结果和通知信息。
运行状态展示当前项目；查询历史继续按现有 run/session 标识定位。
提醒沿用 `submit_summary` 和现有 Outbox 的独立持久化与恢复投递，不能因仅通知失败而重跑模型。
提交提醒与消费输入是两个不同动作：提交时检查输出，ACK 前再检查；提交提醒本身不代表模型轮次已经成功完成。

### 5.3 共用执行目标

引入小型类型化 `MemoryTarget`：保存记忆 scope 和可选项目名，工作区相对目录由应用配置推导。
Digest Dream 生成一个目标，Auto Project 按冻结分组逐个生成目标。
框架在每次执行时绑定目标及 run ID，统一用于列表、检索、Markdown 校验和提醒。
目标由框架生成并校验，模型不能通过 `list_memory` 参数切换目录。
普通后台记录、时间和间隔任务继续使用原有执行与提交流程。

## 6. 共用记忆维护能力

### 6.1 `list_memory`

将内部工具统一为 `list_memory`，不接受模型参数。
返回当前目标目录及目录内所有 Markdown 文件的路径、名称、简介和逐文件诊断。
主题目录以文件为事实来源，不依赖索引判断文件是否存在。
`PROJECT.md` 作为普通 Markdown 入口列出，可以为空且不要求 frontmatter。
其他主题继续要求 `name` 与文件名一致、`description` 为非空句子、正文非空。

### 6.2 `memory-dream`

Skill 只描述通用步骤：阅读输入、列出目录、阅读相关记忆、查找依据、更新或合并、删除失效内容、
修复链接、检查 Markdown、按需提醒。
不规定 `PROJECT.md` 的角色、不复制项目专用 Skill、不写 Todo 流程。
项目入口的意义、从零完善的方法和内容组织全部放在 `initial_task` / `TASK.md`。

每轮从 `MemoryTarget` 渲染 Skill 的 description、标题和正文目录：Personal、Procedural、Wiki
分别明确管理哪一类记忆；Auto Project 明确为“管理和更新项目 `{project_name}` 的记忆”。
Skill 名称始终为 `memory-dream`，中英文共用同一套目标绑定，目录来自配置中的 `digest_dir` 或 `project_dir`。
会话中的 SkillSpec description 与生成文件的 description 保持一致。未领取事件时只提供通用发现描述，
生成正文必须已有目标；生成文件随本轮释放，下一个项目重新渲染，避免串用项目名和目录。

### 6.3 检索和校验

检索在排序前限定到当前项目目录，包含末尾目录边界，避免命中同名前缀或其他项目。
Digest 保留在 digest 范围内关联其他类别的能力。
Markdown 检查共用一个记忆 profile，允许入口文件例外，检查全部目标 Markdown、删除后的引用和变更版本。
项目 Markdown 与 Digest 一样禁止引用临时资源目录，包含正文链接、图片、HTML 和来源元数据。
模型主动检查后，框架在 ACK 前再次检查当前文件，防止检查后修改绕过校验。
Skill 的语义要求不能宣称为文件系统硬隔离；工具路径约束、检索范围和结构校验由代码落实。
`project_dir` 加入 Markdown 索引监听，索引可以从源文件重建。

## 7. Remy 管理入口

新增标准 Base Job `manage_projects`，供 CLI、HTTP、MCP 和 Remy 共用。
Skill 名为 `manage-projects`，默认绑定给 Remy，覆盖创建或复用项目记忆 Runtime、管理项目路径、
接入 Harness 对话记录和核对处理结果的完整流程。
Runtime 创建、启停和执行设置仍由 `manage_proactive_runtime` 负责；`manage_connector` 负责对话来源的采集开关和接收名单。
优先复用 `auto_project`；需要独立执行设置时创建 `agent_type=event`、`memory_scope=project`、
`skills=[memory-dream]` 的 Runtime，绑定 `list_memory`、`search_workspace`、`submit_summary`。
仅向所选 Harness 的 dialogue 产物追加接收方，保留已有接收方及其他产物配置。
请求字段为 `action`、可选 `agent_name`（默认 `auto_project`）、`project_name` 和 `paths`。

```json
{"action":"list"}
```

```json
{"action":"upsert","project_name":"reme","paths":["/Users/yuli/workspace/ReMe","/Users/yuli/workspace/ReMe2"]}
```

```json
{"action":"delete","project_name":"reme"}
```

`list` 返回当前完整映射；`upsert` 原子替换指定项目的完整路径列表；`delete` 幂等移除指定映射。
字段组合严格校验。工具只操作 `memory_scope=project` 的 Runtime，保留现有权限和运行状态约束。
Skill 要求先读取当前值，按用户意图修改并回读核对，不猜测用户未提供的来源目录。
源路径不要求在 ReMe 服务器上存在。

## 8. 实施顺序

1. 写入本设计文档，确认当前工作树边界。
2. 实现路径规范化、映射校验和 MemoryTarget，更新 Runtime/schema/持久化批次。
3. 完成按 cwd 的采集分片、本地与远程事件契约及预算验证。
4. 共用记忆执行流程、列表、检索和 Markdown 校验，实现逐项目提交和恢复。
5. 增加管理 Job、Skill、默认空映射和项目初始任务，更新三个 Dream 的新配置。
6. 更新中英文使用文档和契约，删除被取代的内部工具和参数。
7. 运行重点单元测试、完整单元测试、pre-commit、文档站测试和构建；契约变化时执行 Studio 契约与相关检查。

## 9. 验收标准

- 默认映射为空，无关事件不入项目队列、不启动模型、不产生提醒。
- 相等、后代、相似前缀、嵌套根目录、Windows/POSIX、大小写、无效路径和重复归属都有测试。
- 多个 cwd 只进入对应项目；同项目多个根目录合并；分片只保留自己的轮次和图片。
- 本地与远程接收的项目归属相同，上传和通知设置仍然独立。
- 重启后保留 Remy 修改；配置损坏显式失败；并发修改不同项目不丢失更新。
- 初始化不覆盖已有 PROJECT.md，不自动创建主题或 Notebook 文件。
- 只有 Markdown 通过最终校验才 ACK；临时来源链接和检查后修改不能绕过校验。
- A 成功、B 失败后仅重试 B；冻结批次在映射变更和重启后保持原归属。
- A 先失败时 B 仍可完成；URL 编码的 Windows 绝对路径和反斜杠不能通过可移植链接检查。
- 无实质变化保持静默，有必要时使用现有提醒提交和恢复机制。
- 不保留 `list_digest_memory` 别名或 `_digest_bucket` 参数，不增加兼容说明。

## 10. 验证记录

2026-12-08 实施完成。验收使用 `reme` conda 环境：Python 3.12.13、AgentScope 2.0.11、Anthropic 0.121.0。

| 检查 | 结果 |
| --- | --- |
| `PYTHONPATH=. /Users/yuli/miniconda3/envs/reme/bin/python -m pytest tests/unit -q --tb=short` | 4873 passed，47 skipped；无失败 |
| `tests/unit/test_auto_project_memory.py` | 41 项通过，覆盖路径、映射、分组、恢复、隔离、暂停、文件保留和从零接入两类 Harness 对话 |
| 生成 Skill 格式校验 | 中英文共 10 份通过，覆盖项目管理和四类记忆目标 |
| `pre-commit run --all-files` | 全部通过 |
| `python reme_studio/client/scripts/client-contract.py --check` | 通过；客户端类型和真实投影样例已更新 |
| Studio `npm run typecheck`、`npm test`、`npm run format:check`、`npm run build:static` | 全部通过 |
| 文档站 `npm test`、`npm run build` | 22 项测试通过，45 个构建产物验证通过 |

首次全量检查使用的默认 base 环境依赖版本与仓库声明不符；切换到上述 `reme` 环境后完成全量验收，没有为旧依赖增加代码分支。
CR 复核先用失败测试确认两处问题，再修复：一个项目先失败时继续整理其他项目，后续只重试失败输入；
Markdown 链接先做 URL 解码，再拒绝 Windows 盘符、绝对路径和反斜杠。相关 167 项测试和上述最终全量检查通过。
`manage_projects` / `manage-projects` 的统一命名、项目记忆创建及来源订阅流程、每轮 Skill 目标渲染已纳入最终验收。
新增验证覆盖 SkillSpec 与文件描述一致、自定义记忆根目录、中英文和中文项目名、连续项目间的目标隔离及生成文件清理。
未调用真实模型，未运行外部集成测试，未重启或修改正在使用的个人服务，未部署。
