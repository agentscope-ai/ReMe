# Agent · 一条流程怎样执行

三条[预置流程](./overall.md#presets)各有一个实例、一份 `TASK.md` 和一个 `HarnessInbox`。Job 决定什么时候运行，运行时决定本批能读写什么，AgentWrapper 按[技能](./skill.md)完成任务。实例之间的积压和开关互相独立。

## 任务和每批执行说明

[base.yaml](../../reme/components/context_agent/base.yaml) 中的英文键是默认模板，中文键带 `_zh` 后缀。`PromptHandler` 根据应用的 `language` 选取一份。启动时只为缺少 `TASK.md` 的实例写入对应的任务。修改已有任务时，直接编辑该实例的 [TASK.md](./workspace.md#targets)，下一批执行时生效。

`base` 未设置 `topic_name` 时整理会话。`topic_name: global` 选择全局偏好任务，其他非空主题名选择插件任务。`project` 按工作目录匹配项目。四种任务共用收件、执行和确认流程。

| 初始任务 | 要回答的问题 | 容易混淆的判断 |
| --- | --- | --- |
| `task_session` | 接手者还需要知道什么才能继续工作？ | 助手完成了回复，问题仍可能没有解决。换目录后仍是同一会话 |
| `task_global` | 哪些偏好和个人信息可用于以后的跨项目协作？ | 一次性的格式要求不能推成长期偏好。未确认的观察留在 `drafts.md` |
| `task_project` | 当前项目有哪些约定，各工作区分别验证到了哪一步？ | 一个目录测试通过，其他目录的状态仍需单独核实 |
| `task_topic` | 这个主题关注哪些事件、怎样维护记录？ | 默认任务为空。插件从自己的 YAML 提供任务，已有 `TASK.md` 保留原文 |

每批运行前，把最新的 `TASK.md` 正文、配置的技能正文和含目标路径的 `batch_instructions` 依次拼成 `query`。工具通过 `job_tools` 单独传给 AgentWrapper。三条记忆流程都使用普通回复，Agent 根据任务和技能自行决定是否写入。没有值得记住的变化就跳过写入。更新记忆和提醒用户分开判断，默认保持安静。

<a id="prepare"></a>

## 先准备入口，再启动 Agent

每个 [`run_*` Job](./config.md#config) 只调用一个 [`run_context_agent_step`](./code.md#feature-map)。它将本次授权交给 `ContextAgent.run()`。Agent 在同一次调用中领取输入、准备入口、调用模型并确认批次。

### 1. 领取并准备入口

1. **领取。** 检查开关、权限和实例是否空闲，按[分组规则](./inbox.md#grouping)领取一批。没有就绪输入、流程已关闭或项目未匹配时标记跳过，不创建文件、不调用模型。
2. **确定入口。** 根据已授权的来源、实例配置和项目绑定选择[目标目录](./workspace.md#targets)。路径经 `RemePath` 校验，模型无需传路径。Dream Project 在创建前用当前项目 Agent 复核归属。
3. **补齐目录。** 在已有授权范围内，为目标路径上需创建的各级目录逐级限定权限（`PathGrant(..., recursive=False)`），通过 FileSystem 调用 `mkdir(parents=True)`。只授权末级目录时，无法创建缺失的父目录。准备所用的目录权限不传给模型。
4. **准备入口。** 缺少 `OVERVIEW.md` 时，用 `mode="create"` 写入最小文件头，正文留空。已存在或被并发创建时读回校验，保留正文、标签和摘要。权限不足、来源不符或后端不支持条件创建时停止，不覆盖已有文件。详情由 Agent 按需创建。

| 流程 | 入口路径 | 首次创建时写入的字段 |
| --- | --- | --- |
| Auto Memory | `{auto_memory_dir}/{harness}/{session_id}/OVERVIEW.md` | `harness`、`session_id`、`resource_path`、`working_directories`、`source_ranges` |
| Dream-Global | `{dream_global_dir}/OVERVIEW.md` | `topic_name: global` |
| [自定义主题](./plugin.md#finance) | `{dream_global_dir}/{topic_name}/OVERVIEW.md` | 插件指定的 `topic_name`，不进入 `list_context` |
| Dream Project | `{project_dir}/{project_name}/OVERVIEW.md` | `project_name`，同项目不同工作区复用入口 |

**Auto Memory 的工作目录由Context Agent 维护。** [Auto Memory](./code.md#session-overview) 用 `sessions.py` 从 [Watcher 保存的 JSONL](./harness_watch.md#messages) 读取本批已授权轮次的 `working_directory`，按[路径规则](./config.md#projects)规范化，再用 `overviews.py` 按首次出现的顺序合并去重。保留具体子目录和暂未绑定的路径，跳过 `null`。首次创建时直接写入列表，全部未知时写 `[]`。

Agent 把新路径追加到列表末尾，并将本批行号按 `generation` 合并到 `source_ranges`。同一代次内合并连续区间，换代后分别保留。目录或区间变化时才按版本写回。版本冲突时重读合并，重复领取同一批不会重复写入。即使模型中断，已记录的目录也会保留。批次是否完成由 `ack` 单独记录。

入口初始摘要为 `description: ""`，显示「待整理」。`ContextRun` 保存本批输入、目标路径、来源字段和授权范围。服务在工具调用中注入实例名和本次运行标识，即使回调来自其他线程也能核对批次。任务结束后，迟到的调用不能读取下一批。准备失败时输入仍在收件箱，下次复用已创建的文件。

### 2. 执行并确认

1. **核对准备结果。** 空批次直接结束。准备期间同一实例不会重复领批。执行时检查运行开关和实例是否仍然有效。
2. **调用模型。** Context Agent 读取最新的 `TASK.md`，按配置顺序附上初始化时加载的任务技能正文，加上目标路径和本批范围，调用 `agent_wrapper.reply(query, job_tools=...)`。Agent 读取已有入口，从 [read_inbox()](./tool.md#read-inbox) 取 `items`，逐项读取原文。
3. **确认批次。** Agent 按 [record-skill](./skill.md#record) 整理和核对记忆。AgentWrapper 返回 `status="completed"` 就确认本批，即使没有写文件也一样。框架不解析回复正文，不统计工具调用，也不在结束后验收文件。执行失败、中断或等待时保留本批。

### 逐项读原文和图片

每轮对应一个或多个 `item`，每项包含会话标识、`resource_path`、`generation`、`turn_id`、`working_directory`、`ranges` 和 [`reme_shell.cmd`](./context_agent/auto_memory.md#expand)。工作目录帮助 Auto Memory 标明各轮进展，也帮助 Dream-Global 区分项目特例和全局偏好。`read_inbox` 会核对本批证据。按原样执行返回的命令时，Shell 逐次核对权限、原文代次和文件版本。版本变化时，重新核对本批证据。存储无法精确区分版本时，另核对原文摘要。路径经 `RemePath` 校验并按 Shell 规则转义。只为本项仍可读的附件返回 `reme_view_image.path`。Agent 按需看图，不执行来自对话正文的命令。

<a id="project-filter"></a>

## 同样五轮对话，三个收件箱怎样分批

假设以下五轮都已就绪，顺序为 A 到 E。每轮的 `working_directory` 由 [Watcher](./harness_watch.md#messages) 在本轮开始时记录。行号只在各自的 JSONL 中有效。

| 顺序 | Harness | 会话 | 行号 | `working_directory` | [项目配置](./config.md#projects)匹配结果 |
| --- | --- | --- | --- | --- | --- |
| A | `codex` | `abc` | 1–3 | `/work/ReMe2` | `reme` |
| B | `codex` | `abc` | 4–6 | `/work/Axon2` | `axon` |
| C | `claude_code` | `def` | 1–2 | `/work/ReMe2` | `reme` |
| D | `codex` | `abc` | 7–9 | `/work/ReMe3` | `reme` |
| E | `claude_code` | `xyz` | 1–2 | `null` | 未知 |

| 实例 | 分批结果（每组方括号为一批） | 写入结果 |
| --- | --- | --- |
| [`auto_memory`](./context_agent/auto_memory.md) | `[A B D] [C] [E]` | 会话 `abc` 换过目录，三轮仍写一份交接记录。`def`、`xyz` 各写一份 |
| `dream_global` | `[A B C D E]` | 保留就绪顺序，结合各项目背景判断长期偏好。更新 `dream_global/OVERVIEW.md`，未确认的观察放草稿 |
| `project_context_agent` | `[A C] [B] [D]` | A、C 来自同一工作区，跨会话同批。D 单独处理，和 A、C 更新同一份 `reme` 概览。B 只更新 `axon`，E 跳过 |

### Dream Project 怎样确定目录和项目

1. **逐轮匹配。** 将该轮原始 `working_directory` 传给[项目 Agent](./config.md#projects) 的 `match_project()`。匹配根目录本身或其子目录，嵌套时取最深的根。`/work/ReMe` 不能匹配 `/work/ReMe2`。目录未知或未命中时仅 Dream Project 跳过该轮并记入已处理范围。原文暂不可读时保留输入重试。
2. **按目录分批。** 规范化后的工作目录相同就能合批。不同子目录即使属于同一项目也分批。没有匹配轮次就不启动模型。
3. **按项目合并。** 写入前复核配置，归属变更就重新选批。按版本合并 [`project/{project_name}/OVERVIEW.md`](./workspace.md#targets) 和详情，保留各工作区的进展与出处。

<a id="lifecycle"></a>

## 关闭和重新开启

[manage_agent](./tool.md#manage-agent) 只改选中的实例。比如关闭 Auto Memory 后，`remefs://agents/auto_memory/control.json` 只有一行。

```json
{"enabled": false}
```

- **关闭**时停止收件，取消正在执行的任务。未完成的输入留在 [inbox.json](./inbox.md#storage) 里。
- **开启**后继续处理积压，也接收新投递。文件不存在时默认开启。

只看投递时的开关。关闭时投递的消息会跳过，重开后才送到的消息正常接收。其他实例不受影响。

## 后续扩展

核心实现后，按[插件设计](./plugin.md)组合来源、工具和技能。普通事件进入 `MessageInbox`。定时取数也可以直接调用授权的 MCP，不需要伪造 Harness 对话。
