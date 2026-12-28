# 配置文件

把常用设置写进 YAML，临时改动放在启动命令里。下面把服务端口改为 `2444`，并让 `reme help` 显示中文说明。

## 先选一份现成配置

- [`file_system`](../../reme/builtin/config/file_system.yaml) 支持读写文件、搜索和查询已有摘要，无需模型。
- [`default`](../../reme/builtin/config/default.yaml) 增加会话采集、自动整理和提醒。启动前先[选模型后端](./model_config.md)，确认[允许读取的日志](#roots)。
- [`connector`](../../reme/builtin/config/connector.yaml) 通过 `context` 依赖 `file-system`，提供可选的[屏幕采集](#screen-capture)，默认关闭。这个预设不启动会话采集和 Context Agent。

`reme start` 直接选中 `file-system`、`auto-memory`、`auto-dream` 和 `auto-project`，再加载 `context`、`context-agent` 和 `connector-harness`，共七个[内置插件](./architecture.md#layers)。`file_system` 是预设名，对应的插件名是 `file-system`。

多份 YAML 的 `plugins` 按顺序合并，命令行显式传入的列表会替换选择。例如，单独安装并配置好 `auto-finance` 后，`reme start 'plugins=["auto-finance"]'` 只加载它和 `context-agent`、`context`、`file-system`，不会采集本地会话。若还要保留默认功能，在继承 `default` 的 YAML 中添加 `auto-finance`。详见[插件清单](./plugins/manifest.md#priority)。

## 设置工作区和会话摘要目录 {#workspace}

只改路径可以直接运行 `reme start workspace.root=./notes workspace.session_dir=daily`。想重复使用，就把下面的内容保存为 `notes.yaml`。启动前先[确认采集来源](#roots)并[配置模型](./model_config.md)。

```yaml
extends: default
workspace:
  root: ./notes
  session_dir: daily
language: zh
timezone: Asia/Shanghai
```

```bash
reme config check config=notes.yaml
reme config explain config=notes.yaml --path workspace.session_dir
reme start config=notes.yaml
```

使用本地存储时，一份摘要会写到 `notes/daily/codex/<session_id>/SUMMARY.md`。文件工具使用 `remefs://daily/codex/<session_id>/SUMMARY.md`，查询仍用 `reme list_context type=session`。`daily` 只是目录名，摘要仍按会话保存。修改目录不会搬迁已有文件。更换目录前先停止服务，再用新配置启动。

Python 也接受相同的字段，例如 `ReMe(config="default", workspace={"root": "./notes", "session_dir": "daily"}, language="zh", timezone="Asia/Shanghai")`。

| 要调整的内容 | 配置和默认值 |
| --- | --- |
| 工作区、日志和守护进程 | `workspace.root` 默认 `.reme`。`workspace.state_root` 默认跟随根目录。显式指定的相对路径都从启动目录算起。`workspace.instance` 默认为 `reme-<主机名>` |
| 笔记和资源 | `workspace` 下的 `session_dir`、`project_dir`、`global_dir`、`plugin_dir`、`resource_dir` 默认依次为 `session`、`project`、`global`、`plugin`、`resource` |
| 运行数据 | `workspace.agent_dir` 默认 `reme_agents`，`workspace.storage_dir` 默认 `storage`，`workspace.index_dir` 默认 `indexes` |
| 语言和时间 | `language` 默认 `en`，可选 `zh`。`timezone` 默认 `Asia/Shanghai`，设为 `null` 跟随系统。各计划的 `timezone` 独立设置，默认 UTC |
| 授权和 Agent 环境 | `allowed_paths` 只接受 ReMeFS URI，例如 `["remefs://project/team"]`。默认 `null` 不额外限制，`[]` 禁止访问。`allow_host_python` 默认 `false`，请先了解[执行权限](./python_engine.md)。`environment` 默认为 `{}`，提供 Agent 共用的环境变量，`TZ` 由 `timezone` 决定 |

要使用默认位置，省略 `workspace.root` 或 `workspace.state_root`，也可以填 `null`。空字符串会报错。用 `reme daemon status config=notes.yaml` 和 `reme daemon stop config=notes.yaml` 管理同一实例。如果启动时额外指定了 `root`、`state_root` 或 `instance`，查询和停止时也要带上这些覆盖值。

所有 `*_dir` 都是工作区内的相对路径，不能相同或相互包含。请避开 `agents/`、`skills/`、`location/`、`tasks/`，以及位于工作区内的服务状态目录 `daemon/` 和 `logs/`。`workspace.session_dir` 决定摘要写到哪里。[采集组件](./connector.md)各自的 `settings.root` 决定从哪里读取原始对话。

## 更换存储后端 {#storage}

在 `components.<类型>.<实例名>` 下，用 `backend` 选择实现，`settings` 设置该实例的参数，`refs` 指向依赖的实例。下面新增 SQLite 存储 `notes`，再让预设中的文件系统使用它。已有的本地笔记不会自动导入 SQLite。

```yaml
extends: file_system
components:
  storage:
    notes:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: notes
```

覆盖已有组件时用完整名称，例如 `file-system.default`。同样的方法可以[只给一个 Agent 换模型](./model_config.md#per-agent)。

## 本地运行和启动服务有什么区别？ {#framework-jobs}

`config=file_system` 选择文件服务。框架会根据启动命令自动加载内置 Job，插件提供的 Job 另计。

- **本地运行**时，执行 `reme run config=file_system version` 会从 [`default.yaml`](../../reme/app/builtin/config/default.yaml) 加载 3 个基础 Job 和 3 个运维 Job。普通 Python 嵌入也会加载这 6 个 Job。
- **启动服务**时，执行 `reme start config=file_system` 会自动叠加 [`managed.yaml`](../../reme/app/builtin/config/managed.yaml)，再加载 `manage_service` 和 `manage_task`，共 8 个。守护进程提供 `daemon_client`，供这两个 Job 管理工作进程和独立任务。

内置 Job 中，默认只有 `version`、`help` 和 `health_check` 对 CLI、HTTP 和 MCP 开放。管理类 Job 都设置了 [`expose: false`](./runtime.md#verify)。`reme config check` 和 `reme config explain` 按启动服务时的配置检查，但不会启动服务。

## 写一份自己的配置

内置预设直接写名称，例如 `file_system`。自定义配置写文件路径，支持 YAML 和 JSON。`extends` 中的相对路径从当前配置文件所在目录算起。

在启动目录新建 `mailer.yaml`，继承文件服务预设，只写需要改的设置。

```yaml
extends: file_system
language: zh
service:
  port: 2444
```

在终端一启动。演示用单独的工作区，避免碰到正在使用的笔记。

```bash
reme start config=mailer.yaml workspace.root=.reme-mailer
```

在终端二验证。第一条应该返回 `"ready": true`，第二条应该用中文解释 `shell`。命令名和参数名仍然用英文。

```bash
reme health_check --url http://127.0.0.1:2444
reme help name=shell --url http://127.0.0.1:2444
```

## 只想临时改一次怎么办？

在终端一按 Ctrl+C 停掉刚才的服务，再运行下面的命令。这次用 2555 端口，文件里写的 2444 不会被改掉。终端二也要换成 `reme health_check --url http://127.0.0.1:2555`。

```bash
reme start config=mailer.yaml workspace.root=.reme-mailer service.port=2555
```

启动服务时用 `service.port` 指定监听端口。客户端用 `--url` 或 `REME_URL` 选择服务。

[配置合并](../../reme/app/config/loader.py)时，改 `service.port` 会保留 `service.host`。普通列表整份替换，只有 `plugins` 在多份 YAML 间合并。比如只写 `skills: [custom/team-review]`，原来的两项 Skill 就不在列表里了。更换组件的 `backend` 时要重新填写新后端需要的设置。

应用、内置组件、Job 和 Step 会校验配置字段。把 `commands` 拼成 `comands` 会导致启动失败。

覆盖插件对象时写全名，例如用 `jobs.connector-harness.watch_codex.enabled=false` 关闭 Codex 采集。应用自己定义的对象用短名。

在 Job 的 `defaults` 中设置调用默认值。例如，`jobs.file-system.search.defaults.limit=3` 让一次搜索默认返回最多 3 个文件，`reme help name=search` 和 MCP 工具说明也会显示 3。调用时传入的 `limit` 优先。命令行用 `null` 表示空值，`effort=none` 中的 `none` 是字符串。

要限定可访问路径，参见[只读示例](./runtime.md#reader)。

## 密钥、环境变量放在哪儿？

在启动目录的 `.env` 里一行写一项，例如 `LLM_MODEL_NAME=your-model-name`。配置里用 `${LLM_MODEL_NAME}` 读取这个值，`${LLM_MODEL_NAME:-fallback}` 表示没有定义时用 `fallback`。变量名要和配置里引用的名字一致。

CLI 先读取启动目录中的 `.env`，然后应用启动进程的环境变量，最后应用显式传入的 `--env-file`。同名变量以后者为准。[重启工作进程](./http_api.md#restart)时沿用已解析的环境变量，重新读取所选配置文件。修改 `.env` 后需停止服务再启动，令牌设置见[服务认证](./runtime.md#token)。

## 选择要采集的会话来源 {#roots}

完整服务默认采集 Codex 和 Claude Code 的新对话，**OpenClaw 和 Hermes 默认关闭**。要保留默认来源并开启这两项，把下面的配置保存为 `watchers.yaml`。只想增加一个来源时，删掉另一个来源所在的行。

```yaml
extends: default
jobs:
  connector-harness.watch_openclaw:
    enabled: true
  connector-harness.watch_hermes:
    enabled: true
```

```bash
reme start config=watchers.yaml
```

修改目录不会改变采集开关。见[采集会话](./connector.md#sqlite)了解如何指定目录、用启动参数临时开启采集或关闭默认来源。启动参数优先于环境变量，已有读取进度保存在工作区。

## 开启屏幕采集 {#screen-capture}

安装 [`reme-ai[core]`](./installation.md#install) 并取得录屏权限。先停止占用同一工作区或端口的服务，再运行以下命令。仅指定 `config=connector` 时不会截屏。

```bash
reme start config=connector jobs.connector-screenshot.capture_screen.enabled=true
```

服务每 5 分钟检查一次各个显示器。停止服务后，去掉 `jobs.connector-screenshot.capture_screen.enabled=true` 再启动即可关闭采集。已有截图仍按保留期限清理，详见[截图的保存和去重](./data_collection.md#screen-capture)。

## 配置采集副本的保留时间 {#retention}

`default` 预设用 `cleanup_resources` 清理会话数据。`connector` 预设用 `cleanup_screenshots` 清理截图。两项计划都在每天 UTC 03:00 运行，修改 `timezone` 不会改变计划的时区。

下表列出各预设的默认值。启动时可以单独修改天数，例如 `reme start config=connector components.resource_store.connector-screenshot.screenshots.settings.ttl_days=1`。保留天数必须为正整数，设为 `null` 可关闭对应的到期检查。

| 预设 | 配置项 | 默认天数 |
| --- | --- | --- |
| `default` | `components.resource_store.connector-harness.harness.settings.session_ttl_days` | 90 |
| `default` | `components.resource_store.connector-harness.harness.settings.image_ttl_days` | 7 |
| `connector` | `components.resource_store.connector-screenshot.screenshots.settings.ttl_days` | 3 |

关闭会话图片的独立到期检查后，图片仍会[随会话原文一起清理](./connector.md#retention)。

## 配置 Skill {#skills}

想让外部助手学会用 `reme`，见[接入你的 Agent](./quick_start_agent.md)。想让后台助手遵守团队整理规则，见 [Skill 配置](./skill_config.md)。只想限制能用哪些命令，见[服务与权限](./runtime.md)。

## 进阶设置

### 限制 Shell 和 Python 可用的命令 {#commands}

在文件系统的 `commands` 里写一次命令名，Shell 和 Python 就会共用这份白名单。例如，下面的配置允许两边使用 `cat`、`grep` 和 `rg`，也允许 Shell 通过 `python -c` 运行脚本。

```yaml
extends: file_system
components:
  file_system:
    file-system.default:
      settings:
        commands:
          - cat
          - grep
          - rg
          - python
```

省略 `commands` 会继承上层设置，`commands: []` 禁用命令，但独立的 `reme python` 仍能做计算。`python` 和 `python3` 共用一项权限。要完全关闭 Python，见[只读服务示例](./runtime.md#reader)。

如果希望 Python 只能在项目目录中读取和搜索文件，把下面这段追加到同一份配置中。直接运行的 Shell 仍可使用上面列出的命令。

```yaml
jobs:
  file-system.python:
    steps:
      - backend: fs_python_step
        settings:
          commands:
            - cat
            - rg
          read_paths:
            - project_dir
          write_paths: []
```

在 `reme python` 中执行 `print(sorted(vars(reme)))`，会看到 `['cat', 'rg']`。Shell 的 `fs_shell_step` 也可以设置 `commands`。从 Shell 调用 Python 时，两边的限制同时生效。命令白名单只决定能运行哪些命令，[路径和写入权限](./runtime.md)另行检查。

`grep` 和 `rg` 是两条独立命令，需要分别授权。

### 工具说明与语言

`language` 支持 `en` 和 `zh`。中文优先使用 `description_zh`，缺失时读取 `description`。Job、参数与工具名保持不变。

### 如何读 Prompt 里的条件

方括号中的标签决定模型能看到哪些行。渲染时会去掉标签，工具本身仍会检查权限。任务指令提供目标路径，查询工具直接使用授权范围。

| 模板 | 条件 | 含义 |
| --- | --- | --- |
| reminder_inbox / reminder_outbox | — | 接收方查询和标记已读，发送方查询、添加和撤销 |
| read_inbox | `[harness]` | 如何读完本批会话原文、查看配图和引用关键证据 |
| read_inbox | `[message]` | 条目直接包含消息内容，字段由来源决定 |

`[harness]` 和 `[message]` 互斥。ReMe 根据 Agent 绑定的 Inbox 选择一种输入格式。两种格式都用空参数 `{}` 调用 [`read_inbox`](./context_agent.md#inbox)。任务指令中的 `{path}` 会替换为目标概览的实际路径。

## 配置 Agent 的系统提示词和工具

在 `components.agent_wrapper.<名称>.settings` 中配置普通 Agent 的提示词和工具。省略 `base_system_prompt` 时，Wrapper 使用内置的多语言基础提示词。指定字符串会完整替换默认内容。下面的 Agent 只能调用 ReMe 的 `version` 工具。

```yaml
extends: default
components:
  agent_wrapper:
    reader:
      backend: codex
      settings:
        model: ${LLM_MODEL_NAME:-qwen4-35b-a3b}
        base_system_prompt: 用一句话说明当前服务版本。
        job_tools:
          - version
        native_tools: false
```

用 `cwd` 指定原生工具的工作目录，默认为工作区根目录。相对路径从这里算起，绝对路径指向宿主机目录。

[后台助手](./context_agent.md)每批开启独立会话，从 `components.context_agent.<名称>.settings.job_tools` 选择工具，关闭原生工具。角色取自 [`system_prompt`](../../reme/plugins/context_agent/components/agent/base.yaml)，与普通会话的 `base_system_prompt` 独立。[任务正文](./manage_agent.md#task)作为用户消息单独传入。

`reply`、`reply_stream` 和 `create_session` 不接受临时覆盖提示词和工具。Codex 续聊或复制会话时沿用原系统提示词，改配置后请新开会话验证。

在 `agent_wrapper` 中用 `output_schema` 指定默认输出格式。调用 `reply()` 或 `reply_stream()` 时，可将 `output_schema` 设为 JSON Schema 字典或 Pydantic 模型类，也可用 `output_schema=None` 关闭结构化输出。传入的值只影响本次调用。

会话收尾后，后端将最终结果 [`AgentOutcome`](../../reme/plugins/context_agent/schema/agent_reply.py) 放入 `reply_end.chunk`，只发送一次 `reply_end`。`reply_end.event` 为 `end`，状态只能是 `completed`、`failed`、`interrupted` 或 `waiting`。事件的 `status` 和 `session_id` 必须与最终结果一致。错误信息见 `reply_end.chunk.error`。

`reply()` 通过 `collect_reply()` 按顺序收集 `events`，将结果和事件一起作为 `AgentReply` 返回。`reply_end` 之后只允许出现一次可选的传输结束标记 `DONE`。收到这个标记时，收集器会把它保存在 `events` 中。使用 `collect_reply(stream, on_chunk)` 时，收集器先保存事件和最终结果，再调用回调。回调中对事件的修改不会改变已收集的内容。

模型返回用量时，`total_tokens` 等于 `input_tokens` 加上 `output_tokens`。

Codex 的最终结果以 `reply_end.status` 为准。设置 `output_schema` 后，如果模型返回的 JSON 无效，即使 `reply_end.metadata.native.payload.turn.status` 为 `completed`，最终状态也会是 `failed`。

一条 Codex 通知即使拆成多个片段，也只在 `metadata.native` 中保存一次原始数据。每次收到 `usage` 事件时，`chunk` 表示本轮截至目前的用量。用最新值替换上一次的值，避免重复累加。会话累计用量见 `metadata.native.payload.tokenUsage.total`。

一条 Claude Code 消息拆成多个片段时，只有第一个片段的 `metadata.native` 保存完整的原始消息。分模型用量、权限拒绝记录、待处理的工具请求和 API 错误码可从 `reply["raw"]` 读取。

Claude Code 的 `usage` 事件在 `chunk` 字段中返回用量对象，保留明确上报的零值。如果最终结果中输入和输出的 token 数都未上报，`reply["usage"]` 为 `None`，也不会发送最终的 `usage` 事件。

AgentScope 达到迭代上限时，ReMe 在 `reply_end` 中报告一次失败。SDK 的结束原因见 `reply_end.metadata.native.finished_reason`。

AgentScope 的 `usage` 事件用 `chunk` 记录单次模型调用的用量，`metadata.native` 保留原始事件。设置 `output_schema` 后，AgentScope 会在回复成功后额外调用一次模型，结果保存在 `reply["raw"]["structured_response"]` 中。如果这次调用被内容过滤，最终状态为 `failed`。两个阶段都返回用量时，`reply["usage"]` 包含两者的总和。

AgentScope 在同一工作区共享会话。每个会话状态文件默认最多 256 MiB，可用 `components.agent_wrapper.context-agent.default.settings.session_max_bytes` 设置字节数。同一目录下的 AgentScope 实例应使用相同的值。保存超限时，本轮返回失败并保留回复内容，磁盘上一次成功保存的状态保持不变。

## 确认启动结果

用 [`reme help`](../../reme/app/steps/system/help.py) 查看当前服务允许调用的命令。沿用临时端口时运行 `reme help --url http://127.0.0.1:2555`。如果缺少预期命令，先核对[服务权限](./runtime.md)。
