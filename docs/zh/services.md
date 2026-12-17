---
title: 服务与部署
description: 使用 ReMe 的 HTTP、SSE、MCP 和 Studio 服务，并理解默认安全边界。
---

# 服务与部署

ReMe 可以作为本地 HTTP 服务、独立 MCP Server 或一次性 CLI Job 运行。默认 HTTP 服务监听
`127.0.0.1:2333`；JSON API、SSE、MCP 与可选的 ReMe Studio 使用同一个对外端口。

`reme start` 由守护进程管理 HTTP 服务。独立 MCP 使用自己的进程，内嵌 MCP 与 HTTP 共享同一个应用。`reme start job=version` 只运行一次，结束后释放工作区锁。

## 从 CLI 访问工作区

在第一个终端启动 `reme start config=default`。在另一个终端运行 `reme health_check` 检查连接，再用 `reme help` 查看当前服务的命令。CLI 默认直接调用 HTTP 接口，无需配置 MCP。

```bash
reme shell cmd="rg -n TODO remefs://daily"
reme apply_patch < changes.patch
```

补丁从本机文件 `changes.patch` 读取。先看[完整 CLI 示例](./reference/cli.md#stdin)了解补丁格式。Studio 编辑器通过自己的 HTTP 接口读取版本并保存。[Python 示例](./reference/cli.md#python-files)演示如何用 `reme.cat()` 读取、`reme.sed()` 处理、`reme.tee()` 按版本写回。

## HTTP 服务

在一个终端启动服务并保持运行，以下启动命令任选一条：

```bash
reme start
reme start service.host=127.0.0.1 service.port=8181
```

主机地址也可以使用 `::1` 等 IPv6 字面量；HTTP 和 MCP client 会在连接时正确格式化该地址。
如果服务绑定到 IPv6 通配地址 `::`，ReMe 会向进程内 client 提供可连接的回环地址 `::1`。

在另一个终端通过 CLI client 调用 Job：

```bash
reme search query="用户偏好" limit=5
```

普通 Job 也暴露为 `POST /<job-name>`；以下 HTTP 示例使用默认端口 `2333`：

```bash
curl -s http://127.0.0.1:2333/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"用户偏好","limit":5}'
```

请求体允许 Job 参数位于顶层。响应遵循 `Response`：

```json
{
  "success": true,
  "answer": "...",
  "metadata": {}
}
```

未被 Step 捕获的错误会转换成 `success: false` 的响应。

关闭或重启时，受监管的 HTTP 工作进程最多等待两秒，让正在处理的请求完成。
`service.timeout_graceful_shutdown` 可以缩短这段时间。请求处理和应用清理合计最多八秒，超时后监管进程会终止卡住的工作进程及其子进程。关闭失败会中止重启，并返回非零退出码。

## 远端 Connector

桌面端启动直接进入 Remy，恢复当前连接，默认连接本机。端口空闲时由桌面启动随包后端。移动端首次打开显示连接页。选择远端后，打开「设置 → 数据上报」即可按来源开启本机 Codex 和 Claude Code 采集。两个开关默认关闭，按远端地址和工作区保存到 `settings.json`。首次开启从当前进度开始，暂停再开启会从采集器工作区保存的游标继续。移动端只连接所选服务。

启用至少一个对话源后，桌面端才会启动本机进程运行 `collector` 配置。该配置与 `proactive` 共享两个对话 Cron。每个 Job 通过 `remote_client` 选择目的地，凭据从进程环境读取。桌面端的每次请求都会校验接收方工作区。独立运行时，可将 HTTP 客户端的 `expected_workspace` 设为接收方的 `workspace_dir`，启用同样的校验。下面的配置也可以独立保存，用 `reme start config=./desktop.yaml` 运行。

```yaml
extends: collector
workspace_dir: ~/.reme-desktop-collector
components:
  client:
    cloud:
      backend: http
      base_url: https://example-reme.hf.space
      api_token_env: REME_REMOTE_API_TOKEN
      platform_token_env: REME_REMOTE_PLATFORM_TOKEN
jobs:
  codex_dialogue_cron:
    enabled: true
    remote_client: cloud
```

`proactive` 默认将本机采集结果写入自己的工作区。`service.accept_resource_uploads: true` 允许其他设备上传资源包。上例中 Markdown 继承 Job 的 `cloud` 客户端，JSONL 执行记录按第一步的 `remote_client: null` 保存在本地。需要上传 JSONL 时，在执行记录 Step 上指定 HTTP 客户端。两个 Step 可以指向不同的实例。

1. `POST /files?action=resource` 使用 multipart。`path` 是接收端工作区内**完整的资源包目录**，包含最后一级包名。`metadata` 是原生 `metadata.json` 的 JSON 文本，每个 `files` 部件的文件名对应清单里的一个相对路径。成功返回 `{"path":"…"}`。相同内容重试返回同一路径，已有不同内容返回 HTTP 409。
2. 有接收方时，上传成功后调用 `POST /manage_connector`，提交 `action: send`、`runtime_names` 和 `events`。执行记录事件引用其清单、JSONL 和图片，对话事件引用另一份清单、Markdown 和对话图片。`runtime_names: []` 表示上传后只归档。

接收端通过 `get_client_info.resource_upload_handoffs` 声明上传交接保护。内置采集器会自动在 multipart 的可选
`handoff` 字段中提交冻结的资源根目录和待入队事件，例如
`{"resource_dir":"resource","pending":{"event-id":["auto_memory"]}}`。
接收端将交接状态写入包内 `.upload.json`，在上传完成到事件入队的间隙保留资源；每个接收方持久入队或明确拒绝后解除其保护。
可重试错误会继续保留资料。调用方手动分两步上传和投递时，也应使用该字段；不传该字段的普通归档上传直接遵循资源 TTL。
内置采集器在发布资料包前要求接收端声明支持上传交接保护。

例如，从一个没有图片的 Markdown 包目录上传到 `REME_URL` 指向的接收端。有图片时，为清单中的每张图片追加一个 `files` 部件。

```bash
curl --fail-with-body "$REME_URL/files?action=resource" \
  -H "X-ReMe-API-Token: $REME_REMOTE_API_TOKEN" \
  -F 'path=resource/codex_dialogue/2026-11-15/120000_a1b2c3' \
  -F 'metadata=<metadata.json' -F 'files=@dialogue.md'
```

## Streaming 与 SSE

HTTP 服务会在等待输出时发送 SSE 注释以保持连接。客户端忽略注释，以终止事件判断流结束；断开连接会取消本次请求的 Job。

`backend: stream` 的 Job 仍使用 `POST /<job-name>`，但响应类型是 `text/event-stream`。每个 chunk 使用统一的 streaming schema；失败时会发出错误 chunk，并以终止事件结束。

用 `reme start config=studio` 启动服务后，在另一终端调用流式 Job `chat`。

```bash
curl -N http://127.0.0.1:2333/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"总结我的长期偏好"}'
```

`studio` 通过 `service_info` 查询配置，通过 `list_workspace` 浏览授权目录。`search` 支持关键词、标签或两者一起筛选。Studio 用 `read` 读取 `remefs://` 文档，将返回的 `version` 作为 `write` 的 `expected_version`，避免覆盖并发修改。

`proactive` 配置提供 `ask_agent(query, agent_name=Remy)`，使用固定 Chat Agent 的当前原生会话，
`create_chat_session` 创建并选中新会话。`demo` 继承这两个 Job，并提供 `list_chat_sessions`、
`session_read` 和 `session_status` 用于查看历史与原生会话。MCP 不暴露 Stream Job。

Studio 通过 `list_agents` 独立读取 Agent 列表。`watch_agent_session` 只推送当前会话、活动与心跳。发送 `ask_agent` 时，客户端生成 `request_id`。连接中断后，以相同的 Agent、问题、目标运行和请求 ID 加上 `resume: true` 接回原回复。主动停止使用 `cancel_agent_turn(agent_name, request_id)`。服务在当前进程内保留运行中的请求和最近 128 个完成回执。服务重启或回执过期后，任务客户端可携带原 `run_id` 和已收到的 `resume_turn_id` 从原生会话恢复完成的回答。重新连接不会重复提问。

所选执行器无法读取 Remy 当前历史时，`watch_agent_session` 发送 `history_unavailable` 和对应的 `session_id`。各执行器分别保存原生历史，在同一工作区切换执行器时也可能出现此提示。选择「开始新会话」会调用 `create_chat_session(expected_session_id=...)`，旧历史文件会保留。若另一台设备已经切换，服务返回当前会话。

## 主动智能运行时 {#proactive-runtime}

`proactive` 初始化一个 Remy 和四个后台 Runtime：项目记忆、笔记跟进、金融、科技早报。
它们位于 `components.agent_runtime`；`components.agent_manager.default` 只管理后台任务。
Runtime 持有会话引用、执行锁、独立 Inbox 和 Outbox，Job 负责单轮执行和调度，Step 每次调用重新创建。
共享的 AgentWrapper 和 App Server 仍由 Application 管理。

使用 Claude Code 时，启动 `reme start config=proactive_cc`。该配置使用 Claude Code 原生默认提示词，
通过追加方式注入 Runtime 的角色指令，包括 Remy 的 Chat 提示词。关闭提示词快照，使续聊使用当前追加的指令。
在 Codex 和 Claude Code 预设中，Remy 聊天时可以在 shell 中联网。后台任务的 shell 默认离线，仍可调用网页搜索工具。可在各 Runtime 上设置 `sandbox_network_access`，控制 `workspace-write` 模式下的 shell 联网权限。
`proactive` 和 `proactive_cc` 共用 `LLM_API_KEY`、`LLM_BASE_URL`、`REME_MODEL_NAME`。
Claude Code 的地址需要支持 Anthropic API，预设默认使用 `https://dashscope.aliyuncs.com/apps/anthropic`；
Codex 使用 Responses API。在启动命令或 Studio 中选择执行器预设。Studio 提交启动参数并等待新的服务就绪。

使用 AgentScope 时，启动 `reme start config=proactive_as`。与 `demo` 的两个 LLM 示例一样，默认使用百炼
`https://dashscope.aliyuncs.com/compatible-mode/v1` 的 Responses API 和 `qwen4-max`。
通过 `LLM_API_KEY` 配置密钥，可用 `REME_MODEL_NAME` 切换模型。切换到百炼 Anthropic Messages 时，使用
`LLM_BASE_URL=https://dashscope.aliyuncs.com/apps/anthropic reme start config=proactive_as components.as_llm.proactive.backend=anthropic`。
两个协议均提供服务端 `web_search`。AgentScope 默认关闭沙箱并启用 Read、Glob、Grep、Edit、Write 和 Bash，
可用 Read 查看本地图片。只读查询和通知分支仅保留只读工作区工具。Remy 默认使用 xhigh，后台使用 low。
原生上下文压缩的触发比例为 0.6，保留比例为 0.1。

```bash
# 终端一：启动服务
reme start config=proactive
# 终端二：查询或创建任务
reme manage_proactive_runtime action=list
reme manage_proactive_runtime action=create agent_type=event agent_name=experiment_watch \
  task_description='跟进实验日志；异常和结束时提醒，正常进展只记录。'
```

`manage_proactive_runtime` 支持 `list/create/status/update/delete/query`。所有后台任务共用私有 Job `run_proactive_agent`。
预设 Runtime 的 `initial_task`、`skills`、`job_tools` 和会话选项统一配置在 `components.agent_runtime` 下。
Runtime 只在 TASK.md 不存在时写入初始文本，每轮执行读取当前文档，保留用户修改。
动态创建支持 `task_description`、`skills`、`job_tools`，由 AgentManager 应用 `runtime_defaults` 并检查
`allowed_job_tools`；工具的可信注入约束由部署配置指定。触发类型和会话绑定创建后固定，同名恢复时保留。
每个任务的动态运行配置保存在工作区内的 `config.json` 中。
创建、状态和更新返回原始运行信息：运行设置在 `config`，`running` 表示正在执行；列表返回 `items/total`。
客户端 Agent 视图仍由 `list_agents` 和会话接口提供。

创建时须传 `agent_type=event`、`agent_type=time` 或 `agent_type=interval`。固定日程用 `schedule` Cron 表达式，按应用时区执行。
间隔任务通过 `first_delay_minutes` 和 `interval_minutes` 设置首次延迟和成功后的等待时间，后者传 `null` 表示只执行一次。
创建后触发类型、skills 和工具绑定固定。`update` 可修改已有执行设置和默认间隔，等待中的间隔任务可用 `next_delay_minutes` 单次改期。
暂停让当前轮完成，删除取消执行并保留工作区文件。同名恢复沿用工具绑定和历史。
`manage_proactive_runtime action=status` 返回 `TASK.md` 的工作区相对路径 `task_path`。Studio 用通用的 `load_file` 和 `save_file` 读写该路径。保存时将读取返回的 `metadata.mtime` 作为 `expected_mtime` 提交。

`notify_windows` 使用应用时区的 `{start,end}` 时段列表，格式 HH:MM，默认
`[{"start":"09:00","end":"12:00"},{"start":"14:00","end":"23:00"}]`。命中任一时段即可提醒，`[]` 表示不限时段。
含起点、不含终点，可跨午夜，起止相同表示全天。只控制提醒处理和发送，不改变任务执行时间。
已有任务的 config.json 需要使用此列表字段。

Remy 的个人记忆通过 `components.agent_runtime.Remy.initial_memory` 创建到 `{reme_agent_dir}/Remy/MEMORY.md`，
已有内容保留。`components.agent_runtime.Remy.notification_config` 控制 P0 延迟（默认 0 秒）、P1 空闲（10 秒）、P2 空闲（1800 秒）。
P0 可以进入正在执行的前台原生轮次，P1/P2 等待前台空闲。普通提醒受任务 enabled 和 notify_windows 限制，间隔任务已提交的结束提醒继续遵守提醒窗口。

### 位置历史

Studio 可按连接开启位置采集，原始记录写入独立的 `location/` 日志，Remy 通过 `location_list` 读取。开关、采样边界、接口和离线行政区配置见[位置历史](./location_history.md)。

### 资料接入与采集控制

先启动 `reme start config=proactive`，再通过 HTTP 或 MCP 调用 `manage_connector`。
预设采集器和自定义 SSE 订阅使用同一来源视图；预设 ID 为 `preset:<job-name>`，订阅 ID 为 `source_<uuid>`。

| 动作 | 输入和行为 |
| --- | --- |
| `list` | 只传 action；通过 items/total 返回统一来源视图。 |
| `create` | name、非空 runtime_names，以及 `binding: {url: "https://example.com/events"}`；固定 SSE/CloudEvents，不需要 format、trigger_type。 |
| `update` | source_id，以及 name、outputs、enabled 中至少一项；未传字段保持原值，不接受 null 修改。 |
| `send` | runtime_names 和非空 events；按目标返回 deliveries、rejected、errors。 |

`list` 为每个来源返回 `outputs`，每个产物独立携带 `source`、`kind`、`runtime_names`、`remote_client`、
最近采集时间、待投递数和错误。产物直接从现有 Job Steps 推导；YAML 仍在各 Step 配置 `runtime_names`
和 `remote_client`，不新增一套 outputs 配置。Studio 总览保留一个采集节点，来源详情中分别编辑各产物。
预设采集器的接收名单修改按产物保存在 `{metadata_dir}/proactive/connectors` 中；
未覆盖的产物使用对应 Step 的 YAML 名单，界面不回写 YAML 文件。

更新时，`outputs` 将产物的 `source` 映射到完整接收名单；省略的产物保持原值，[] 表示该产物只归档、
不投递新事件。SSE 订阅只有一个 `cloudevents` 产物。本地目标必须已存在且能接收事件，远端目标由接收服务校验，
名单忽略大小写不能重复。`remote_client` 仍通过 YAML 配置。
`update enabled=false` 暂停整个采集任务，`enabled=true` 恢复；改名不改变身份。已保存批次保留原目标和来源名称，
来源开关与 Runtime 的执行开关相互独立。

```json
{"action":"update","source_id":"preset:screen_capture_cron","name":"项目观察","enabled":false}
```

只修改 Codex Markdown 的接收方、保留 JSONL 的投递设置：

```json
{"action":"update","source_id":"preset:codex_dialogue_cron","outputs":{"codex_dialogue":["auto_memory","notebook_follow_up"]}}
```

采集器先发布完整工作区资料包，再投递 Event。SSE GET 接口返回 text/event-stream，每条 data 是一个
CloudEvents 1.0 JSON 对象。原文和首次接收时间保存在 `{resource_dir}/cloudevents`，订阅定义和投递检查点
保存在 `{metadata_dir}/proactive/sources`。事件身份由 CloudEvents source + id 决定，同身份内容变化会报错。
配置成功不等于已连接、投递成功或已处理；统一来源视图区分 enabled、available、connected、待投递数和错误。
单个订阅定义损坏时，按来源报告错误，不阻止其他订阅及服务启动；修复原文件后重启加载。
手工修改订阅定义后需重启加载，更新接口会拒绝覆盖尚未加载的改动。

重启携带已提交的 Last-Event-ID 恢复，历史补发依赖上游。错误或拒绝保留待投递事件并阻止游标推进。
HTTP 204 停止重连，直到显式恢复或重启。SSE 单行及事件缓冲上限为 1 MiB；不配置自定义鉴权头或平台特有握手。
自建采集脚本继续通过 action=send 投递工作区相对路径的 Event，source=time 保留给框架。
时间来源直接从 Runtime 计划生成；Studio 按来源类型显示默认图标。

### 提醒提交与恢复

后台任务使用 EventInbox，输出经 NotificationOutbox 交给 Remy 的 NotificationInbox；Remy 用 ChatOutbox 向原生用户会话追加回复。
任务成功完成且输出校验通过后才确认输入。使用 proactive-record 时，文件头包含提醒决策 reminder_priority（P0/P1/P2/skip）及 reminder_message；
记录技能要求 Agent 在结束前回读并修正输出。模型失败、超时或输出校验失败时，清理本轮未被外部修改的草稿，保留输入，下一轮重新执行。
输入回执落盘后，通知交接可在重启后恢复，无需重新推理。

通知可以引用 daily 记录，也可以直接携带摘要。记录型通知从 daily Markdown 读取正文及等级；记忆整理任务使用私有
`submit_summary(messages, priority="P2")` 将一句提醒直接写入发件箱，不创建 daily 文件。仅在需要用户决策或有值得同步的实质变化时提醒，空 messages 不写入发件箱，普通整理、小事和无变化保持静默。需要用户决策时用 P1，明确需要立即处理时才用 P0。同一轮重复提交相同提醒保持幂等，提交不同提醒会报错。
已入箱摘要在后续模型失败时保留，重启后继续恢复投递。AgentReminder.id 是源记录路径或内联通知 ID，读取详情时原样传入。
接收方 InboxReceipt 保存 send/skip 处理事实，
发送方 Outbox 只保存交付事实；ChatOutbox 关联原生消息。`read_at` 表示 Remy 已处理，不表示用户已读。
提醒分支只读源记录，通过 `submit_chat_reply(action="send", content=...)` 或 `action="skip"` 提交；skip 不传 content。
提交前重新检查源文件、前台轮次、原生会话版本及发送方设置，过期决定不能发送或确认。
ChatOutbox 在调用原生写入前持久化 `dispatching`；结果不确定时，继续占用原批次，重启后也一样，直到历史确认原来的固定消息 ID。
只有尚未开始投递的意图或原生会话保护、协议明确拒绝的请求可以撤销并重新决策；一次空历史不能证明已开始投递的回复被拒绝。

`agent_manager_loop` 调度后台任务，`chat_notifications_loop` 调度提醒，二者均为 BackgroundJob。
`run_chat_agent`、`run_proactive_agent`、`process_chat_notifications`、`submit_chat_reply`、`check_markdown` 和 `submit_summary` 均不对服务公开。
前台 ask_agent 负责外层流的 DONE。任务页通过 `run_id` 指定正在查看的运行。缺省时选择正在执行的一轮，空闲时选择最近一次成功运行。目标运行成功提交后，问题和回答作为只读问答写入同一会话。目标运行失败或取消时返回错误。

每个 Runtime 按名称绑定 ReMe 技能。Remy 打开主会话时，按配置语言将绑定的内置技能渲染到
`{reme_agent_dir}/{agent_name}/skills/.generated/` 下。如果生成的文件已被编辑，Runtime 会保留原文件，在可用路径重新生成。同一会话的多次提问复用这些文件。
开启新会话时重新生成，关闭 Runtime 时清理。后台任务在每次自动执行期间持有自己的技能文件，完成、失败或取消时清理。
后台任务的只读追问和 Remy 通知分支使用空技能清单。

用户自建技能位于 `{reme_agent_dir}/{agent_name}/skills/{name}/SKILL.md`，在 YAML frontmatter 中填写 `name` 和 `description`，配套文件可放在旁边。

Wrapper 的 `skills` 接受 `{name, description, path}` 列表。system prompt 只列出选中的 ReMe 技能和工作区相对路径，列表为空时省略整段。
Codex、Claude Code 和 AgentScope 各自管理原生技能设置。Job 工具由 `job_tools` 单独绑定。

绑定 `proactive-record` 的后台任务在创建会话前，将每日记录目录、本轮输出路径、回看时长和搜索次数写入技能文件。

工作流负责选择执行 Job。
公共提示词加载器位于 `reme/utils/prompt.py`，Runtime 初始化不再反查执行 Step。
本轮 query 和输入模板位于 `reme/steps/proactive/agent.yaml`，通过 `jobs.run_proactive_agent.steps[0].prompt_dict`
定制，使用 `query`、`record_instruction`、`event_input`、`time_input` 及对应的 `_zh` 键。
Runtime 的 `prompt_dict` 用于角色和初始化文本。
Notebook 自动写入限制由可信 Runtime 配置注入，在 manage_notebook 工具中检查。

源码见 [组件](../../reme/components/proactive/)、[工作流](../../reme/steps/proactive/) 与 [配置](../../reme/config/proactive.yaml)。

### 主动智能总览订阅

先启动 `reme start config=proactive`，再通过 HTTP `POST /watch_proactive_overview` 订阅，
请求为 `{}` 或 `{"agent_names":["auto_memory"]}`。可选名单筛选后台 Runtime，共享 Remy 自动包含。
该只读 StreamJob 不执行模型、不创建原生会话、不领取输入，也不确认提醒；现有会话和详情 Job 继续保留。

每个 `data` 类型的 StreamChunk 携带以下一种事件：

- `snapshot {epoch, revision, as_of, overview}`：整体替换 `sources`、`agents`、`event_inbox`、
  `remy_inbox`、`reminders`、`workspace` 六部分；`errors` 单独报告无法读取的事实。
- `update {epoch, previous_revision, revision, as_of, changes, transitions}`：按集合和业务身份替换、移除对象，
  change 的 value 为 null 时移除。动作带稳定 ID，关联成功入队、领取批次、提交记录、投递提醒和形成最终消息。
- `heartbeat`：通常每 15 秒发送一次存活信号。错误和结束沿用 StreamChunk 的 `error`、`done` 契约。

每次连接都先返回权威快照；慢客户端落后于有界动作缓冲时也重新接收快照。
版本水位取读取开始时的值，快照读取期间发生的变化仍由后续增量补齐，不要求生产者空闲。
增量的 epoch 和 previous_revision 必须与本地匹配，否则重连；快照历史不播放动画，实时动作按 ID 去重。
Studio 共享客户端提供 `watchProactiveOverview` 和 `ProactiveOverviewModel`，包含重连、版本检查和减少动态效果支持。
订阅共享有界读取投影，内部持久变更和执行活动会及时刷新，外部文件修改最长约五秒校验一次。
Agent 的 `waiting_reason / waiting_until / retry_at` 与调度器共用判断；当前执行提供工具和 turn_id，
执行记录保留本轮输入和产物，等待信息不重复存入每份执行记录。

收件箱待处理数和处理中数互不重叠。入队时间和来源快照由 Inbox 入箱记录保存，独立于原始 Event。
提交回执保留输入、来源、执行和文件关联，包括有记录但没有提醒的情况。
提醒只包括已发送的原生消息，投递、Remy 处理和用户阅读分别表示。
提醒查询区分创建时间和真实投递时间，未确认投递时 delivered_at 为空；delivery 与 remy_processing
分别表示发送方和接收方状态，尚未入队时接收状态为空。
工作区返回原始相对路径，正文和编辑仍使用已有文件 Job。契约见[公共模型](../../reme/schema/proactive_overview.py)。
已登记来源的目标以当前配置为准，历史事件保留原来源快照，不恢复已经移除的连线。
工作区保留配置入口、每个任务最近三条投递的记录、当前/最近执行产物，以及最近列表所引用的文件；
历史投递不会全部加入工作区。完整历史继续通过原有详情和分页 Job 查询。


## MCP

只处理工作区内的文件时，直接连接 `http://127.0.0.1:2333/mcp`。需要在 Agent 本机和工作区之间传文件时，使用下方的本地 stdio 接入。两种方式选一种即可。

默认 HTTP 服务在同一个端口提供 MCP 与文件传输。

```yaml
service:
  backend: http
  mcp_enabled: true
  mcp_path: /mcp
  mcp_stateless_http: false
```

也可以改用独立 MCP Service：

```bash
reme start service.backend=mcp service.transport=stdio
reme start service.backend=mcp service.transport=sse service.port=2333
reme start service.backend=mcp service.transport=streamable-http service.port=2333
```

MCP 只注册已启用、允许对外服务且 `enable_tool` 为真的非流式 Job。用 `service.jobs` 限制范围，例如 `[shell, apply_patch, upload, download]`。配置中使用原始 Job 名。网络 MCP 不会打开服务所在机器的磁盘路径。

### 文件传输 {#file-transfers}

**通过工具调用**。在 ReMe 所在机器启动 `reme start config=default`。在 Agent 所在机器安装 ReMe，准备一个专用目录，并让宿主用 stdio 启动以下命令。把 `/work/share` 换成已有目录的绝对路径，跨机器时将 `host` 和 `port` 改为服务实际地址。启用认证时，在本地进程的环境中设置 `REME_API_TOKEN`。

```json
{
  "mcpServers": {
    "memory": {
      "command": "reme",
      "args": ["mcp", "transfer_dir=/work/share", "host=127.0.0.1", "port=2333"]
    }
  }
}
```

`reme mcp` 转发普通 MCP 工具调用，并根据 HTTP 服务开放且允许用作工具的传输接口注册以下工具。只有这个本地进程读写 `local_path`。它通过 `POST /upload` 和 `POST /download` 收发文件内容。服务器对 `remefs_path` 执行工作区权限和大小检查。

| 本地 MCP 工具 | 参数 |
| --- | --- |
| `reme_upload` | `{"local_path":"/work/share/plan.md","remefs_path":"remefs://resource/plan.md"}` |
| `reme_download` | `{"remefs_path":"remefs://resource/plan.md","local_path":"/work/share/copy.md"}` |

**通过 CLI 调用**。从包含 `plan.md` 的目录执行以下命令。CLI 直接使用本机路径，无需另启 stdio 进程。

```bash
reme upload local_path="$PWD/plan.md" remefs_path=remefs://resource/plan.md host=127.0.0.1 port=2333
reme download remefs_path=remefs://resource/plan.md local_path="$PWD/copy.md" host=127.0.0.1 port=2333
```

文件和目录使用相同参数。相同文件会跳过，覆盖不同内容需显式传入 `overwrite=true`。返回结果包含路径和复制、跳过的文件数。若上传中断且结果未知，先核对目标再重试。

单机使用独立 stdio 服务时，可直接执行 `reme start service.backend=mcp service.transport=stdio service.transfer_dir=/work/share`。此命令自行启动工作区，适合没有运行中 HTTP 服务的场景。

### 文件操作

Agent 通过 `reme_shell` 阅读和搜索文本，用 `reme_apply_patch` 修改 UTF-8 文件。前者使用 `remefs://` 地址，后者的补丁头用工作区相对路径。

```json
{"cmd":"sed -n '1,3p' remefs://daily/meeting.md"}
```

```json
{"patch":"*** Begin Patch\n*** Update File: daily/meeting.md\n@@\n-TODO 发布文档\n+DONE 发布文档\n*** End Patch"}
```

`*** Add File` 会覆盖已有文件。只改一处时用 `*** Update File` 并提供足够的上下文。多项修改依次执行，失败时已完成的修改会保留。`changed_paths` 使用逻辑 URI。

用 `reme_python` 组合多步操作。按版本保存时，在读取前先取 `reme.stat(path).version`，确认版本有效后将它传给 `reme.tee()` 的 `expected_version`。脚本在 WASI 沙箱中运行，无法直接访问宿主磁盘或网络。通过 MCP 调用 Shell 的 `python -c` 需要同时开放 `python` 工具。

每个 Step 选择一个绑定了 Storage 的 FileSystem。同一个 `remefs://daily/a.md` 在 Local 对应工作区下的文件，在 SQLite 对应数据库内的文件节点。

如需使用当前仓库的引擎源码，在仓库根目录运行 `python -m pip install ./rust`。

`reme_shell` 每次调用独立。用 `rg --help` 查询支持的选项。目录搜索默认覆盖可见文本文件，`reme.grep()` 使用相同规则。只搜 Markdown 时传 `-g '*.md'` 或 `glob="*.md"`。例如，`rg --files remefs://project/{src,tests} | rg 'base.py' | head -5` 从两个目录列出的文件名中筛选前五条匹配。第二个 `rg` 只读管道输入。

用 `d=$(ls -td remefs://project/tmp/pytest-* | head -1); tail -16 "$d/service.log"` 读取最近修改的目录里的日志。变量只在本次调用内有效。`$(...)` 只运行获准的命令，去掉输出末尾的换行，结果作为一个值使用。可以用 `if …; then …; else …; fi` 筛选，再把 `for …; do …; done` 的输出接到管道。

用 `cat >remefs://project/check.py <<'PY'` 写入多行原文，最后单独写一行 `PY`。文件路径用授权的 `remefs://` URI。`2>/dev/null` 保持原样，只丢弃当前命令的错误输出，不访问宿主设备。权限和资源限制仍会报错。

读取同一个文件时，CLI 使用 `reme shell cmd="cat remefs://digest/a.md"`，Python 使用 `reme.cat("remefs://digest/a.md").text`。

### 查看工作区图片

`reme_view_image` 的 `path` 接受 `remefs://...` 文件 URI 和可选清晰度 `detail`（`high` 或 `original`）。HTTP 返回预览的 `answer.image_url`、`width` 和 `height`。MCP 返回一个图片内容块。文件读取遵守 FileSystem 配置的读目录和本次调用授权的路径范围。

运行 `reme start config=default`，客户端连接 `http://127.0.0.1:2333/mcp`，用 `{"path":"remefs://resource/screenshot.png"}` 调用 `reme_view_image`。服务启用认证时，通过 `X-ReMe-API-Token` 请求头传入实例 token。Python 客户端可用 `await client.call_tool_result("reme_view_image", arguments)` 获取有序的 MCP 内容块与错误标志。

使用本地示例时，按所用客户端选择一条命令注册服务。

```bash
codex mcp add memory --url http://127.0.0.1:2333/mcp
claude mcp add --transport http memory http://127.0.0.1:2333/mcp
```

### 内置 Agent

AgentScope 和 Codex 注册 `reme_shell` 和 `reme_apply_patch`，Claude Code 通过内置服务注册 `mcp__reme__shell` 和 `mcp__reme__apply_patch`。三者共用同一份 Skill，按本次会话实际注册的名字调用。设置 `language: zh` 使用中文。可用 `skills` 添加工作区技能。

`job_tools: all` 选择会话可见的操作。传入原始 Job 名列表可以缩小范围，`[]` 表示不授权。内置工具需要配置 `components.agent_wrapper.default.transfer_dir` 才能传文件。Studio 也可用环境变量 `REME_TRANSFER_DIR` 设置这个本机目录。只读沙箱不提供下载。续聊和分叉沿用原授权，修改目录后要新建会话。

三个后端共用布尔参数 `native_tools`。普通 wrapper 默认关闭，只提供已授权的 ReMe 工具。新建 `chat` 会话时默认开启，额外提供后端原生工具。后端已有的工具名单和沙箱限制仍然生效。用 ReMe 工具操作 `remefs://` 文件，用原生工具处理本机路径。

在 `components.agent_wrapper.default` 设置 `native_tools: true` 可修改普通会话的默认值。也可以在 `chat_step` 设置 `native_tools: false`，或在 Python 新建会话时传 `await wrapper.create_session(native_tools=False)`。续聊和分叉沿用创建时的设置。需要切换时，请新建会话。

Codex 使用会话级配置关闭原生工具。ReMe 在 Codex 私有目录中生成一份模型目录副本，保留原模型的上下文长度和推理设置。同一个 app-server 可同时处理两种会话。

## ReMe Studio

安装 `reme-ai[core,studio]` 后，运行 `reme start config=studio` 启用 ReMe Studio。

```text
http://127.0.0.1:2333/
```

可通过配置关闭或指定自定义构建：

```yaml
service:
  web_enabled: false
  # web_static_dir: /absolute/path/to/static
```

静态资源缺失不会阻止 Job API 启动。

### 后端设置

运行 `reme start config=studio` 启动 Studio，在另一个终端用 `reme service_info fields='["launch_config"]'` 查看本次启动配置。

父进程在冷启动时读取一次项目的 `.env`，同名系统环境变量优先。每次重启重新读取 YAML，用初始环境和本次环境覆盖展开变量，再合并显式 CLI 参数。Studio 修改仅在当前父进程生命周期内有效。需要持久保留的设置写入启动命令、YAML 或部署环境。

向 `POST /service_info` 发送 `{"fields":["launch_config"]}`。从 `answer.launch_config` 读取 `run_id`、环境变量类型和凭据设置状态。向 `POST /restart_service` 提交完整的 `cli_args` 和 `env` 对象。

```json
{"cli_args":{"config":"studio","workspace_dir":"/data/reme"},"env":{"LLM_BASE_URL":"https://provider.example/v1"}}
```

Studio 将表单转换为 CLI 和环境覆盖。自定义服务端 YAML 的组件可通过完整 CLI 参数编辑。ReMe 按常规 YAML 与 CLI 合并规则启动，语音 Job 的启用状态由配置决定。Studio 通过 `service_info` 解锁，重启就绪探针独立于配置的 Job。

省略覆盖项会恢复首次环境或 YAML 默认值。已覆盖的密钥可用 `{"keep":true}` 保留，也可输入新值替换。使用 `If-Match` 携带当前 run ID 可检测过期编辑。HTTP 202 表示已接受重启。Studio 用 `If-Match` 携带重启返回的 run ID，轮询 `GET /health_check`。新进程就绪后返回匹配的 ID，缺少 ID 或值不符时返回 HTTP 412。切换端口时无需转发 API 令牌。需要详细健康信息时，按实例的鉴权设置调用 `POST /health_check`。

ReMe 子进程直接提供 Studio 和 Job，替换进程期间监听会短暂中断。如果校验通过后启动仍失败，请查看服务日志并重新启动。HTTP 接口共用实例鉴权。重启只开放给受管 HTTP 实例，不注册为 MCP 工具。

由代理终止 HTTPS 时，保留公网 `Host` 并设置 `X-Forwarded-Proto: https`。启用 `service.proxy_headers=true`，将 `service.forwarded_allow_ips` 限定为可信代理的 IP 或 CIDR。仅在监听端口只能由可信代理访问时使用 `*`。

部署私有魔搭创空间或 Hugging Face Space 时，参见[云端部署指南](cloud_reme.md)。

## 笔记项目

笔记（Notebook）包含待办（Todo）和想法（Idea）。统一入口是 `manage_notebook`，后台跟进任务是
`notebook_follow_up`，Studio 显示为“笔记跟进”。默认项目存储为 `default`，中文显示“默认”，英文显示 `default`。
创建时省略项目或传入空白值会归入默认项目；从 Idea 创建 Todo 时，省略项目则继承 Idea 的项目。

先用 `reme start config=proactive` 启动服务，再在另一个终端查询项目和明细。

```bash
reme manage_notebook action=list_projects
reme manage_notebook kind=todo action=list project=reme scope=all
reme manage_notebook kind=idea action=list project=reme scope=all
```

项目名的前后端清理规则一致：去掉首尾的 Unicode 空白、ASCII 分隔控制符和 BOM（`U+FEFF`），
再转小写并规范 Unicode。例如 ` ReMe ` 和 `REME` 都使用 `reme`；
空白名称使用 `default`。前后端校验单个跨平台目录名，最多 255 个 UTF-8 字节。允许中文和空格；
拒绝路径分隔符、保留符号、控制字符、`.`、`..`、结尾的点和 Windows 设备保留名。
`.lock`、`.pending.json` 和 `.notebook-` 前缀保留给内部事务文件。

工作区使用 `project_dir=project`，与 `daily/` 平级。首次向项目写入条目时初始化四个文件：

```text
project/<project>/
├── todos.json
├── ideas.json
├── todos_archive.jsonl
└── ideas_archive.jsonl
```

未归档文件保存 JSON 数组，归档文件每行保存一条完整记录，不限制条数、不按编号分片。
项目归属由目录决定，落盘条目不重复保存 `project`，API 返回时补上。归档、恢复和调整项目时移动条目，
保留 ID 和 Idea 关联。归档逐行读取；修订或恢复时安全重写相关归档，跨文件操作支持中断恢复。
提交事务日志前检查文件和目录的写入权限，拒绝指向同一实际目录或文件的不同目标。
在 macOS 上还会检查替换现有文件所需的删除权限。
恢复时也会先检查所有尚待写入的目标，再开始发布。

`manage_notebook action=list_projects` 扫描项目目录，返回 `total` 和 `items`，每项包含
`project`、`todo_count`、`idea_count`。空项目保留并显示零条；`scope=active|archive|all`
决定统计范围，默认 `all`。只读查询不创建项目。列表指定 `project` 时只读该目录，
省略时跨项目查询，统一筛选、排序和分页。按 ID 操作仍无需提供项目。
调用受到 `_allowed_paths` 限制时，只发现和读取授权范围内的项目文件；显式访问未授权项目会被拒绝。
只有文件级授权时，仅初始化获准访问的文件。

创建前先发现并复用已有项目；没有明确归属时使用 `default`。Studio 的新建和编辑表单提供可搜索的项目选择器。
新名称建议使用英文 `snake_case`，例如 `release_plan`。

Todo 默认 `pending`（待开始），开始后可设为 `in_progress`（进行中）。完成或取消时设为 `closed` 并自动归档，
可同时用 `close_note` 记录结果或原因。重新打开会清除本次关闭时间和备注。

活跃待办默认按计划日期排序。用 `reme manage_notebook kind=todo action=list order=created` 可按创建时间倒序查看，未记录创建时间的待办排在末尾。
Studio 的待办视图也可以切换这两种顺序。

`notebook_follow_up` 由事件触发，与 `auto_memory` 接收同一份新增 Codex 和 Claude Code 对话。笔记使用 `manage-notebook` 查找相关
Todo 和 Idea，先读完 Todo 的进展，再按新依据追加、更正或撤回进展，也可以把已开工的 Todo 改为 `in_progress`。
条目的新增、关闭、Idea 修改和关联变更交给 Remy。需要用户决定的事项逐条写入 Markdown，说明条目、新依据和下一步，再按统一流程投递。

Studio 内部请求使用 `type="notebook"`，记录操作使用 `kind="todo"` 或 `kind="idea"`，
公共的 `list_projects` 不传 `kind`。

## 一次性 Job

需要脚本式执行而不常驻服务时：

```bash
reme start job=search query="用户偏好" limit=5
```

它会切换到一次性 CLI Service，但仍经过正常的 Application、Component 和 Job 生命周期。

## 服务发现

```bash
reme find_reme
```

ReMe 会记录本机运行服务的启动参数。普通 `reme <action>` 优先使用实际运行服务的 backend、host、port 和 transport；找不到运行服务时才回退到本地配置。

## 安全边界

启用 Python Job 时，HTTP 或 MCP 服务监听非回环地址必须设置 `REME_API_TOKEN`。

HTTP 服务默认绑定 `127.0.0.1`。可在环境变量或 `.env` 中设置 `REME_API_TOKEN` 来启用实例鉴权，进程环境变量优先。未设置或值仅含空白时关闭令牌校验，包括重启接口。更换令牌时，修改部署配置并重启整个服务。

未设置令牌时，API 客户端可通过 `localhost`、回环 IP 或监听配置中的主机名或 IP 访问。通配监听（`0.0.0.0` 和 `::`）也接受网络 IP 地址。通过其他主机名访问时需要设置 `REME_API_TOKEN`，包括公网代理域名和 Docker Compose 服务名。

启用鉴权后，HTTP 客户端通过 `X-ReMe-API-Token` 请求头访问 Job、SSE、启动配置、重启、健康检查、OpenAPI 和公共 MCP 端点。令牌缺失或错误时返回 HTTP 401。独立 MCP 服务的网络传输也校验这个请求头。Studio 可以直接加载登录页，输入正确令牌后，当前浏览器标签页会按服务地址记住它。

本地 stdio 连接无需令牌。`reme mcp` 连接开启鉴权的 ReMe 服务时，HTTP 与 MCP 客户端都会从本机环境读取 `REME_API_TOKEN`。

Web 与 API 使用同源部署。远程使用时启用 HTTPS，并通过平台入口限制访问或设置实例令牌。Job 可读写工作区文件，可用 `service.jobs` 限制对外开放的 Job。

## OpenAPI

HTTP 服务使用 FastAPI。启用 HTTP 服务时，可以通过 `/docs`、`/redoc` 和 `/openapi.json` 查看当前配置实际注册的端点；Studio 的 SPA fallback 不会覆盖这些保留路径。
