---
title: 基础配置
description: ReMe 配置文件、环境变量、命令行覆盖和核心组件配置。
---

# 基础配置

ReMe 使用 YAML 或 JSON 描述 Service、Job 和 Component。默认配置位于 `reme/builtin/config/default.yaml`；启动时可以选择其他配置，再用命令行覆盖其中的字段。

内置配置目录中，以 `_` 开头的文件不会注册为可选配置。只有托管的 HTTP 服务会自动合并 `_managed.yaml`，启用重启功能。

## 配置优先级

配置按下面的顺序合并，靠后的值优先：

1. 已启用插件提供的 `application_defaults`。
2. 选中的配置文件；未指定时使用内置 `default`。
3. 命令行 dot notation 覆盖。

## 选择预设

| 启动命令 | 继承自 | 能力 | 安装包 |
| --- | --- | --- | --- |
| `reme start config=file_system` | — | 文件操作、检索、索引维护 | `reme-ai` |
| `reme start` 或 `reme start config=default` | `file_system` | 监听 Codex 和 Claude Code，整理会话、全局偏好和项目记录 | `reme-ai[core]` |
| `reme start config=studio` | `default` | 增加 Web 界面、聊天、联网搜索、定位与语音 | `reme-ai[core,studio]` |
| `reme start config=connector` | `file_system` | 仅提供可选的本地截图任务，默认关闭 | `reme-ai[core]` |

`default` 和 `studio` 会读取本机 `~/.codex/sessions` 和 `~/.claude/projects`，可分别用 `REME_CODEX_SESSIONS` 和 `REME_CLAUDE_PROJECTS` 指定其他目录。首次启动跳过已结束的历史轮次。整理任务会把选中的对话交给配置的模型，请先核对 `LLM_BASE_URL`、`LLM_MODEL_NAME` 和 `LLM_API_KEY`。仅使用文件服务时选择 `file_system`。

使用自定义配置时运行 `reme start config=/absolute/path/to/app.yaml`。受管进程单独注入 `_managed.yaml` 中的重启 Job。

`config` 支持内置配置名以及 `.yaml`、`.yml`、`.json` 文件。覆盖采用深度合并，不会因为修改 `service.port` 而丢失 `service` 下的其他字段。
可选的 `cookbook` 变体继承 `default`，并组合独立安装的 Auto Fin、Daily Paper 与钉钉插件；配置加载前必须提供三个
钉钉应用凭据环境变量。该配置还会启用 `text-embedding-v4` 向量检索，默认通过 AgentScope 使用
`${LLM_MODEL_NAME:-qwen3.8-max}`，并让钉钉桥接通过 Claude Code 复用 `LLM_MODEL_NAME` 与 `LLM_API_KEY`。

在另一个终端运行 `reme help` 查看默认服务的 Job 和 CLI 别名。CLI 会自动发现正在运行的服务配置。

## 值的解析

CLI 参数使用 `key=value`，前导 `-` 或 `--` 也会被接受：

```bash
reme start --service.port=8181 --service.web_enabled=false
```

值支持：

- `null`、布尔值、整数和浮点数；
- JSON 数组和对象；
- JSON 引号字符串；
- 普通字符串。

类似 `007` 的前导零字符串以及 `nan`、`inf`、`Infinity` 不会被转换成数字。需要保留 `true`、`false` 等字面字符串时，使用 JSON 引号：`value='"true"'`。

## 环境变量

配置文件会递归展开两种表达式：

```yaml
api_key: ${LLM_API_KEY}
base_url: ${LLM_BASE_URL:-https://example.com/v1}
```

`${VAR}` 在变量未定义时会报错；`${VAR:-default}` 使用默认值。ReMe 还会从命令启动目录向上查找 `.env`，最多检查五级父目录。

不要把密钥提交到配置文件或 Git。推荐把密钥放在 `.env` 或进程环境中。

## Application 字段

| 字段 | 默认值 | 作用 |
|---|---|---|
| `app_name` | `ReMe` | 应用显示名称 |
| `workspace_dir` | `.reme` | 用户拥有的 workspace 根目录，会规范化为绝对路径 |
| `index_dir` | `indexes` | 可从工作区重建的索引和图谱 |
| `agent_dir` | `reme_agents` | Agent 工作目录 |
| `storage_dir` | `storage` | 存储后端数据目录 |
| `auto_memory_dir` | `auto_memory` | 按来源和会话整理的交接记录 |
| `dream_global_dir` | `dream_global` | 全局偏好和主题记录 |
| `resource_dir` | `resource` | 外部资料 |
| `daily_dir` | `daily` | Daily memory |
| `digest_dir` | `digest` | 长期整理后的记忆 |
| `project_dir` | `project` | 各项目的概览和详情 |
| `timezone` | 系统时区，兜底 `Asia/Shanghai` | Cron、日期和梦境流程使用的 IANA 时区 |
| `language` | 空 | LLM 交互默认语言。内置 ReMe 技能、Context Agent 初始任务和每批执行说明在 `zh` 及其变体（如 `zh-CN`、`zh_TW`）下使用中文，其他值和空值使用英文。已有 `TASK.md` 保持原样。 |
| `plugins` | `[]` | 为当前 Application 启用的已安装插件 |
| `service` | HTTP | 服务端配置 |
| `jobs` | 默认 Job | Job 名到 Job 配置的映射 |
| `job_history_limit` | `100` | 每个 Job 在应用内存中保留的已结束执行记录数；运行中的记录始终保留 |
| `components` | 默认组件 | 按类型和名称组织的组件配置 |

所有子目录都相对于工作区。内置索引的 `source_dirs` 和文件工具的权限列表可以引用目录设置。例如设置 `daily_dir: notes/today` 后，列表中的 `daily_dir` 会指向 `remefs://notes/today`。显式写入的 `remefs://` 路径保持不变。为避免扩大权限，普通笔记目录不能与会话原文、交接记录、全局记忆或私有状态目录重叠。覆盖列表会替换整份列表，权限列表设为 `[]` 即不授予对应权限。

省略 `timezone` 时，ReMe 启动时优先使用 `TZ` 中有效的 IANA 时区名，否则探测系统时区。
设置 `timezone: Asia/Shanghai` 可在不同机器上沿用原来的默认时区。显式设置 `timezone: null` 时，从 `TZ` 或主机原生时区配置解析本地规则。Cron、采集器、每日记忆和过期清理日期共用这些规则。
`TZ` 使用 `America/New_York` 等 IANA 名称，也可不设置该变量。ReMe 解析进程时区时，遇到空值、无效名称、POSIX 规则字符串或文件路径会报错。

## 项目工作目录

默认配置会初始化 `project_context_agent`。在它的 `projects` 下为每个项目列出一个或多个绝对路径，默认 `{}` 不匹配任何目录。下面的配置让两个工作目录都归到 `reme`。

```yaml
extends: default
components:
  context_agent:
    project_context_agent:
      projects:
        reme: [/work/ReMe2, /work/ReMe3]
        axon: [/work/Axon2]
```

匹配时使用原始工作目录。根目录和它的子目录都可命中，嵌套时取最深的根。同一个根分给两个项目会导致初始化失败。修改配置后重启生效。映射用于判断每轮对话的项目归属，不授予访问这些目录的权限。用 `reme list_projects` 查看生效的映射。

## 文件存储

`components.file_system.default.storage` 选择 `components.storage` 中的组件名。默认启用 `local`。
切换时，在 `file_system.yaml` 的副本中取消目标组件的注释，修改 `storage`，并注释掉不用的组件。切换不会搬迁已有文件。

| 组件名 | `remefs://daily/a.md` 的位置 |
| --- | --- |
| `local` | 本机工作区下的 `daily/a.md` |
| `sqlite_default` | 本机工作区下的 `storage/sqlite/sqlite_default.db` 中的文件 |
| `ssh_default` | 通过 SSH 执行系统命令，访问远端 `path` 下的 `daily/a.md` |
| `sftp_default` | 通过 SFTP 子系统访问远端 `path` 下的 `daily/a.md` |

两种远程存储都只需要在本机安装 `reme-ai[core]`。远端无需 Python 或 ReMe。
SSH 需要 POSIX Shell 和 GNU 或 BSD 文件工具。SFTP 不执行 Shell 命令，覆盖已有文件需要服务器支持 POSIX rename。
先创建独立的远端绝对目录，路径中不能有符号链接。请使用只允许访问该目录的账号，避免其他进程同时修改目录。
SFTP v3 时间戳精度为秒，外部程序在同一秒内等长改写文件可能无法检测。

`host` 可填 `user@hostname` 或 SSH 配置别名。可以指定 `port`、`identity_file` 和 `known_hosts`，请提前核验主机密钥。
每次请求默认超时 `timeout_seconds: 30`。断线后先核对远端文件，再重启服务。索引和工作区锁留在本机。

如果远端已经运行 ReMe，可直接调用远端服务，例如 `reme shell host=server port=2333 cmd="cat remefs://daily/a.md"`。
这里的端口是 ReMe 服务端口。只指定 `--port` 时，主机沿用客户端配置。

## 限制 Python 文件操作 {#python-files}

下面的配置允许 `reme python` 读取 `daily` 和 `digest`，只向 `digest` 写入。它保留了检索和生成交接清单需要的方法。

```yaml
extends: file_system
components:
  file_system:
    default:
      python:
        exposed_ops: [cat, head, tail, sed, stat, grep, tee]
jobs:
  python:
    steps:
      - backend: fs_python_step
        file_system: default
        read_paths: ["remefs://daily", "remefs://digest"]
        write_paths: ["remefs://digest"]
        ops: [cat, head, tail, sed, stat, grep, tee]
        commands: [cat, head, tail, sed, stat, rg, tee]
```

`exposed_ops` 按 Python 方法名设置上限。Step 的 `ops` 可进一步缩小范围，省略时继承上限，填 `[]` 禁用所有文件方法。使用命令的方法还要通过 `commands` 检查。其中 `reme.grep()` 需要 `rg`。若要允许补丁，在两处方法列表中加入 `apply_patch`。

这些设置约束 Python 脚本。独立的 `shell` 和 `apply_patch` Job 有各自的目录权限。Shell 中的 `python -c` 只能使用两边都允许的范围。调整权限后请新建会话。

## Job 启停

`jobs.<name>.enabled` 默认为 `true`，适用于所有 Job 类型。禁用的 Job 保留配置，但不启动、不暴露接口，
通过 `Application.run_job()` / `run_stream_job()` 调用时会报错。由宿主插件负责调度时，可以关闭 ReMe 的 Dream cron：

```bash
reme start jobs.dream_cron.enabled=false
```

重启服务后生效。独立的 `auto_dream` 接口仍可调用，其他 Job 继续运行。
`enable_serve` 独立控制接口暴露：`enabled=true, enable_serve=false` 允许本地调用。
Background Job 仅在内部运行。Cron Job 默认不对外开放。

`jobs.<name>.enable_tool` 控制 MCP 和内置 Agent 能否把 Job 注册成工具，默认开启。默认配置通过 `reme shell` 和 `reme apply_patch` 读写文本。Studio 另有用于编辑器的 `/read` 和 `/write`，两者都设置了 `enable_tool: false`。`job_tools` 和 `service.jobs` 不能绕过这个开关。工具列表变更后，请新建会话。

`jobs.<name>.track_execution` 对 background/cron Job 默认开启，对 base/stream Job 默认关闭。
可以显式覆盖，例如 `reme start config=studio jobs.chat.track_execution=true` 为前台聊天开启记录。
执行记录仅保存在内存中，重新创建 Application 后清空。`job_history_limit=0` 仅保留运行中的记录。
查询方式与 Step 路径见 [Job 执行状态](./operations.md#job-执行状态)。

## Cron 初始化

Cron 在启动时用后台任务执行一次可选的 `init_steps`。到达定时时间或收到 `wake_on` 事件时执行 `steps`。两组可以使用相同的步骤。下面的 Job 在启动时记录版本，每天按应用时区在凌晨 3 点检查健康状态。

```yaml
service:
  backend: http
jobs:
  nightly_check:
    backend: cron
    cron: "0 3 * * *"
    enable_serve: true
    init_steps:
      - backend: version_step
    steps:
      - backend: health_check_step
```

手动调用只运行选中的一组，保留下一次定时触发时间。省略 `phase` 或传 `scheduled` 执行 `steps`，传 `init` 执行 `init_steps`。未配置初始化步骤却请求初始化、阶段参数无效、同一 Job 已在运行时，调用会返回失败。Cron 保留 `phase` 参数，传给 Step 前会移除它。

| 调用入口 | 定时阶段 | 初始化阶段 |
| --- | --- | --- |
| HTTP | `POST /nightly_check`，请求体 `{}` | `POST /nightly_check`，请求体 `{"phase":"init"}` |
| MCP | `reme_nightly_check`，参数 `{}` | `reme_nightly_check`，参数 `{"phase":"init"}` |
| 服务 CLI | `reme nightly_check` | `reme nightly_check phase=init` |
| Python | `await app.run_job("nightly_check")` | `await app.run_job("nightly_check", phase="init")` |

要通过 HTTP、MCP 或服务 CLI 调用，请设置 `enable_serve: true`。如果配置了 `service.jobs`，还要把 Job 名加入列表。服务未运行时，可用 `reme start config=example.yaml job=nightly_check phase=init` 在本地单次执行。这个模式会跳过 Cron 自动调度，也可以执行私有 Job。

同一应用内，配置相同 `lock_group` 的 Job 依次执行。每轮从第一步到最后一步持锁，等待定时触发和重试期间释放锁。默认的两个索引 Job 共用 `lock_group: indexes`，核对结束后再刷新排队的变更。

启动执行失败时，默认由 supervisor 退避重试，成功后进入定时调度。`supervisor: false` 会让任务在启动失败后退出。定时执行失败会记录错误并等待下次触发。每轮使用新的 Step 和上下文，等待期间不产生执行记录。步骤应允许重复执行。

Step 返回 `success=False` 时后续步骤仍会执行，最后检查共享响应。抛出异常会中断本轮。内置的 `reconcile_indexes` 据此汇总三个索引的核对结果。`refresh_indexes` 会在文件变更时合并刷新，并定时处理积压的变更。

### 会话采集和整理

`default` 中的 `watch_codex` 和 `watch_claude` 按 `agent_names` 投递会话引用。每个 Context Agent 自动使用同名 Inbox 和它的文件系统。一个 `run_context_agent_step` 负责领取、准备入口和执行，模型返回 `completed` 后确认。`reconcile_indexes` 定时核对后按 `image_ttl_days` 和 `session_ttl_days` 清理图片和原文副本。默认分别保留 7 天和 90 天，单独设为 `null` 可关闭对应清理。

## LLM 配置

默认 LLM 使用 OpenAI-compatible 接口：

```yaml
components:
  as_llm:
    default:
      backend: openai
      model: qwen3.7-plus
      context_size: 200000
      credential:
        api_key: ${LLM_API_KEY:-}
        base_url: ${LLM_BASE_URL:-}
```

可注册的内置 backend 包括 `openai`、`anthropic`、`dashscope`、`deepseek`、`gemini`、`moonshot`、`ollama` 和 `xai`。实际字段由对应 AgentScope model wrapper 决定。
使用 Gemini 对话或向量模型时，额外安装 `agentscope[model-gemini]==2.0.13`，其中要求 `google-genai>=3.3.0`。

基础文件操作、BM25 检索、wikilink 遍历和 `proactive_read` 不需要 LLM。`auto_memory`、`auto_resource`、
`auto_dream` 和 proactive refresh 等演化流程需要可用 LLM。

## 联网搜索

安装 `reme-ai[core]` 后，`studio` 的 `dashscope_search` Job 使用 DashScope SDK 调用 `qwen3.8-flash`，独立于上述 LLM 配置。
在一个终端设置 Key 并启动服务：

```bash
export DASHSCOPE_API_KEY=sk-xxx
reme start config=studio
```

在另一个终端调用 `reme dashscope_search query="Qwen 最新模型"`。
未配置 Key 不影响服务启动，但此 Job 调用会返回失败。
结果的 `search_info.search_results` 保留供应商返回的来源字段，`content` 是单独的模型生成正文；
网页正文和摘要不保证提供。模型、搜索策略和超时配置见 `reme/builtin/config/studio.yaml`。

## 决策模型配置

`as_decision_model` 是不依赖供应商的概率决策模型接口；当前的 `agentscope` 适配器通过 AgentScope `2.0.13` 调用 TypeSafe API。
它接受共享的文本或 JSON object 与命名问题，返回二分类概率、选项分类或评分结果。

以下示例仅适用于提供 `decision` 扩展的历史版本。当前发行包不提供此扩展。

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `DECISION_MODEL_BACKEND` | `agentscope` | 决策模型后端 |
| `DECISION_MODEL_NAME` | `null`（适配器默认值） | 模型名或别名 |
| `DECISION_MODEL_API_KEY` | 空 | TypeSafe API key，决策调用时必须提供 |
| `DECISION_MODEL_BASE_URL` | `null` | 可选 API 地址；空值使用 SDK 默认地址 |

启用组件的配置示例：

```yaml
components:
  as_decision_model:
    default:
      backend: ${DECISION_MODEL_BACKEND:-agentscope}
      model: ${DECISION_MODEL_NAME:-null}
      credential:
        api_key: ${DECISION_MODEL_API_KEY:-}
        base_url: ${DECISION_MODEL_BASE_URL:-null}
      timeout: 30
      max_retries: 2
      retry_delay: 0.5
```

`timeout` 是单次请求的超时秒数；`max_retries` 是首次请求之外的重试次数；`retry_delay` 是初始退避秒数。
这三个字段通过 YAML 或 CLI 覆盖配置，重试由 SDK 执行。

内置 `decision_demo` 配置通过 `extends: default` 继承默认 HTTP/MCP 服务、组件和 Job，并增加决策模型与
可通过服务调用的 `decide` Job。默认后台任务也会启动。先在一个终端启动服务：

```bash
export DECISION_MODEL_API_KEY=your-typesafe-api-key
reme start config=decision_demo \
  components.as_decision_model.default.timeout=15
```

再在另一个终端调用，客户端会发现正在运行的服务配置：

```bash
reme decide state="我的账户被重复扣款，请尽快处理"
```

调用会把 `state` 和问题发送给 TypeSafe。省略 `questions` 时，demo 同时判断是否紧急、选择客服类别和评估优先级。
可以完整替换演示问题，也可以传入 JSON object：

```bash
reme decide \
  state='{"request":"我的账户被重复扣款","channel":"email"}' \
  questions='{"urgent":{"type":"binary","instructions":"是否需要紧急处理？"}}'
```

问题的 `type` 支持 `binary`、`choice`、`score`。`binary` 可提供 `criteria.true` / `criteria.false` 描述；
`choice` 需要非空 `criteria` object，key 是类别，value 是描述或 `null`；`score` 需要非空的有序描述列表，
分数从零开始。问题可提供 `instructions`。显式传入空的 `questions` 会报错，不会退回 demo 默认问题。

`reme decide` 显示标准 Response JSON，决策结果位于 `answer`，包含 `model`、`content`、
`usage`、响应标识和时间等信息。`content` 按问题名组织，保留概率与置信度；评分分布的整数 key 在 JSON 中变为字符串。
Step 同时写入请求内的 `context.data["decision_result"]`，可供后续 Step 消费，不自动写入记忆文件。
SDK 错误沿用 BaseJob 的 `success=false` 契约。

在自己的 Job 中使用 `decision_demo_step`，通过 Step 配置 `as_decision_model: <组件名>` 选择命名组件。
新增供应商时，实现 `BaseAsDecisionModel` 并注册 backend；Job 按组件名选择模型。当前适配器使用 AgentScope classifier
schema 定义问题与答案。接口见 `reme/components/as_decision_model/`。`model` 为 null 时使用适配器默认模型。

工具历史压缩使用同一决策模型接口：先启动 `reme start config=decision_compaction`，再在另一终端调用
`reme compact_context`，传入 `messages` 以及需要的保护和预算选项。返回值是建议的快照，归档和应用由调用方负责。
请求 token 预算使用预留开销的估算值，与宿主模型的 tokenizer 独立。

完整策略、SVG 图解及真实模型用例见[基于决策模型的上下文压缩](./context_compaction.md)。

## 语音识别与合成

设置 `DASHSCOPE_API_KEY` 后，按需打开语音识别和语音合成。两者默认关闭。

```bash
reme start config=studio jobs.asr.enabled=true jobs.tts.enabled=true
```

在另一个终端调用：

```bash
reme tts text="你好，这是 ReMe 的语音测试。"
```

`asr` 接收 Base64 `audio`、`audio_format`（`wav`、`mp3`、`pcm` 或 `opus`）与可选的 `sample_rate`，
answer 为识别文本；静音返回空字符串。`tts` 在标准响应的 answer 中返回 Base64 `audio`、`format`、
`sample_rate` 和 `is_last=true`。供应商调用失败时返回 `success=false`。

Step 通过 `asr: <组件名>` 和 `tts: <组件名>` 选择组件；模型、音色、供应商 `parameters` 与超时配置在
`components.asr` 和 `components.tts` 下。缺少语音凭证不影响启动。
DashScope 语音使用原生 `/api/v1` 地址，与 OpenAI 兼容的 LLM 地址分开配置。

新增 backend 时实现 `BaseASR.transcribe` 或 `BaseTTS.stream`；`BaseTTS.synthesize` 统一收集同一个音频流。
组件之间传递音频 bytes，Step 处理 Base64 传输；录音与播放由客户端负责。
接口见 `reme/components/asr/`、`reme/components/tts/` 和 `reme/schema/speech.py`。

## Embedding 配置

向量检索默认关闭。只设置 `EMBEDDING_API_KEY` 不会自动启用它；还需要同时启用 `as_embedding`、`embedding_store`，并把它连接到 `file_store`：

```yaml
components:
  as_embedding:
    default:
      backend: openai
      model: text-embedding-v4
      dimensions: 1024
      credential:
        api_key: ${EMBEDDING_API_KEY}
        base_url: ${EMBEDDING_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
  embedding_store:
    default:
      backend: local
      as_embedding: default
  file_store:
    default:
      backend: local
      embedding_store: default
      keyword_index: default
      file_graph: default
```

修改 embedding 模型或维度后，应重新构建 embedding 索引。

通过 `components.agent_runtime` 配置 Remy、后台任务、执行 Wrapper 和提醒延迟；`components.agent_manager.default` 选择管理的后台身份。Inbox 与 Outbox 由每个 Runtime 持有。参见[主动智能运行时](./services.md#proactive-runtime)。

## Service 和 Job

`components` 配置可复用的能力，`jobs` 编排 Step，`service` 选择对外入口。内置服务后端有 `http` 和 `mcp`。插件可以注册其他后端。`service.jobs` 省略时开放可服务的 Job，设为 `[]` 时不发布任何 Job。单次执行使用 `reme start job=version`。

最小 HTTP 配置：

```yaml
service:
  backend: http
  host: 127.0.0.1
  port: 2333
  web_enabled: true
  mcp_enabled: true
  mcp_path: /mcp
```

用 [CLI 别名](./reference/cli.md#cli-aliases) `recall: search` 让 `reme recall` 调用 `search`。HTTP 路径为 `/search`，MCP 工具名为 `reme_search`，`service.jobs` 填写 `search`。

内置 Agent 要传输本机文件时，将 `components.agent_wrapper.default.transfer_dir` 设为已存在的专用目录绝对路径。使用 Studio 配置时也可设置环境变量 `REME_TRANSFER_DIR`。留空时不注册本机传输工具。外部 Agent 通过[本地 MCP 进程](./services.md#file-transfers)指定自己的目录。

Job 由 backend、参数 schema 和顺序执行的 Step 组成。

```yaml
jobs:
  example:
    backend: base
    description: Example job
    parameters:
      type: object
      properties:
        text: { type: string }
      required: [text]
    steps:
      - backend: example_step
```

设置 `enable_serve: false` 可以保留内部 Job。Cron Job 需要显式设置 `enable_serve: true` 才能对外提供接口。

## 查看服务信息

用 `reme start config=studio` 启动服务后，在另一个终端查询工作区和可用 Job。

```bash
reme service_info fields='["workspace_dir","jobs"]'
```

完整字段定义见 `reme/schema/application_config.py`。默认配置见 `reme/builtin/config/default.yaml`，扩展配置见 `reme/builtin/config/studio.yaml`。
