# 配置文件

先用一个文件服务验证 YAML，再按需要增加模型、采集来源和权限。启动前用 `reme config check` 检查配置，用 `reme config explain` 查看调度、公开接口和[字段来源](../../app/src/config/plan.py)。

## 写一份自己的配置

内置预设直接写名称，例如 `default_as`。自定义配置使用文件路径，例如 `mailer.yaml` 或 `./mailer.json`。裸名称 `mailer.json` 会被当作预设名。`extends` 中的相对路径从当前配置文件所在目录算起。

在启动目录新建 `mailer.yaml`，只加载文件系统插件，指定语言和端口。

```yaml
plugins:
  - file-system
language: zh
service:
  port: 2444
```

在终端一启动。演示用单独的工作区，避免碰到正在使用的笔记。

```bash
reme config check config=mailer.yaml
reme config explain config=mailer.yaml --path service.port
reme start config=mailer.yaml workspace.root=.reme-mailer
```

第二条命令返回的 `source` 应指向 `mailer.yaml`，说明端口由这个文件指定。服务启动后，在终端二连接该端口验证。第一条应该返回 `"ready": true`，第二条应该用中文解释 `shell`。命令名和参数名仍然用英文。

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

[配置合并](../../app/src/config/loader.py)时，改 `service.port` 会保留 `service.host`。普通列表整份替换，只有 `plugins` 在多份 YAML 间合并。比如只写 `skills: [custom/team-review]`，原来的两项 Skill 就不在列表里了。更换组件的 `backend` 时要重新填写新后端需要的设置。

应用、内置组件、Job 和 Step 会校验配置字段。把 `commands` 拼成 `comands` 会导致启动失败。

配置只写短名。例如，`jobs.watch_codex.enabled=false` 关闭 Codex 采集任务。引用助手时写实例名 `auto_memory`，选择它的实现时写 `backend: memory`。同一应用中，同一类型的名称必须唯一。不同组件类型可以各有一个 `default` 实例。

在 Job 的 `defaults` 中设置调用默认值。例如，`jobs.search.defaults.limit=3` 让一次搜索默认返回最多 3 个文件，`reme help name=search` 和 MCP 工具说明也会显示 3。调用时传入的 `limit` 优先。命令行用 `null` 表示空值，`effort=none` 中的 `none` 是字符串。

要限定可访问路径，参见[只读示例](./runtime.md#reader)。

用 [`reme help`](../../app/src/steps/system/help.py) 查看当前服务允许调用的命令。沿用临时端口时运行 `reme help --url http://127.0.0.1:2555`。如果缺少预期命令，先核对[服务权限](./runtime.md)。

## 预设和插件如何组合 {#presets}

内置预设按[模型后端](./model_config.md)区分。`reme start` 使用 `default`。`default_as` 和 `default_cc` 继承它，移除 Codex 服务并替换模型后端。三份预设都采集本地 Codex 和 Claude Code 会话，交给会话、项目、全局三个记忆助手整理。Remy 接收提醒。[屏幕采集](#screen-capture)默认关闭。启动前请核对[允许读取的日志](#roots)。运行 `reme config explain config=default_as` 可以只看计划，不启动服务。

要直接选择[插件](./architecture.md#layers)，省略 `config=`，显式传入插件列表即可跳过内置预设。

- `reme start 'plugins=["file-system"]'` 提供文件操作、索引和已有摘要查询，无需模型。
- `reme start 'plugins=["context"]'` 还会注册上下文层的实现，不启动采集器或助手。
- `reme start 'plugins=[]'` 只加载框架。

多份 YAML 的 `plugins` 列表按顺序合并。命令行显式指定列表会替换插件选择。要让领域助手与内置助手一起运行，在自己的文件中写 `extends: default` 并添加对应插件。详见[插件配置优先级](./plugins/manifest.md#priority)。

## 本地运行和启动服务有什么区别？ {#framework-jobs}

单独选择 `file-system` 就可以运行文件服务。框架会根据启动命令自动加载内置 Job，插件提供的 Job 另计。

- **本地运行**时，执行 `reme run 'plugins=["file-system"]' version` 会从 [`default.yaml`](../../app/src/builtin/config/default.yaml) 加载 3 个基础 Job 和 3 个运维 Job。普通 Python 嵌入也会加载这 6 个 Job。
- **启动服务**时，执行 `reme start 'plugins=["file-system"]'` 会自动叠加 [`managed.yaml`](../../app/src/builtin/config/managed.yaml)，再加载 `manage_service` 和 `manage_task`，共 8 个。工作进程通过 `Application(daemon_client=...)` 传入客户端，并负责关闭它。两个管理 Job 直接使用该客户端，无需在 `components` 中配置。

内置 Job 中，默认只有 `version`、`help` 和 `health_check` 对 CLI、HTTP 和 MCP 开放。管理类 Job 都设置了 [`expose: false`](./runtime.md#verify)。`reme config check` 和 `reme config explain` 按启动服务时的配置检查，但不会启动服务。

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

在 `components.<类型>.<实例名>` 下，用 `backend` 选择实现，`settings` 设置该实例的参数，`refs` 填依赖的实例名。下面新增 SQLite 存储 `notes`，再让插件的默认文件系统使用它。已有的本地笔记不会自动导入 SQLite。

```yaml
plugins:
  - file-system
components:
  storage:
    notes:
      backend: sqlite
  file_system:
    default:
      refs:
        storage: notes
```

这里的 `default` 是要修改的文件系统实例名。同样的方法可以[只给一个 Agent 换模型](./model_config.md#per-agent)。

## 密钥、环境变量放在哪儿？

在启动目录的 `.env` 里一行写一项，例如 `LLM_MODEL_NAME=your-model-name`。配置里用 `${LLM_MODEL_NAME}` 读取这个值，`${LLM_MODEL_NAME:-fallback}` 表示没有定义时用 `fallback`。变量名要和配置里引用的名字一致。

CLI 先读取启动目录中的 `.env`，然后应用启动进程的环境变量，最后应用显式传入的 `--env-file`。同名变量以后者为准。[重启工作进程](./http_api.md#restart)时会重新读取所选 YAML。省略 `env` 就沿用上次成功启动的环境，传入 `env` 就整组替换可修改的环境变量。修改 `.env` 后需停止服务再启动，令牌设置见[服务认证](./runtime.md#token)。

## 选择要采集的会话来源 {#roots}

完整服务默认采集 Codex 和 Claude Code 的新对话，**OpenClaw 和 Hermes 默认关闭**。要保留默认来源并开启这两项，把下面的配置保存为 `watchers.yaml`。只想增加一个来源时，删掉另一个来源所在的行。

```yaml
extends: default
jobs:
  watch_openclaw:
    enabled: true
  watch_hermes:
    enabled: true
```

```bash
reme start config=watchers.yaml
```

修改目录不会改变采集开关。见[采集会话](./connector.md#sqlite)了解如何指定目录、用启动参数临时开启采集或关闭默认来源。启动参数优先于环境变量，已有读取进度保存在工作区。

## 开启屏幕采集 {#screen-capture}

安装 [`reme-ai[core]`](./installation.md#install) 并取得录屏权限。先停止占用同一工作区或端口的服务，再运行以下命令。三份预设都默认关闭截图。下方命令也会启动记忆助手和[会话采集器](#roots)。

```bash
reme start config=default jobs.capture_screen.enabled=true
```

服务每 5 分钟检查一次各个显示器。停止服务后，去掉 `jobs.capture_screen.enabled=true` 再启动即可关闭采集。已有截图仍按保留期限清理，详见[截图的保存和去重](./data_collection.md#screen-capture)。

如果只需要截图，将 [default.yaml](../../reme/builtin/config/default.yaml) 复制为 `screen.yaml`。保留 `plugins: [context]`，只取 `components.resource_store` 和 `components.connector` 中的 `screenshots`，以及 `jobs` 和 `schedules` 中的 `capture_screen`、`cleanup_screenshots`。在这份文件中开启截图 Job。先运行 `reme config explain config=screen.yaml` 核对计划，再运行 `reme start config=screen.yaml`。

## 配置采集副本的保留时间 {#retention}

三份预设都用 `cleanup_resources` 清理会话数据，用 `cleanup_screenshots` 清理截图。两项计划都在每天 UTC 03:00 运行，修改 `timezone` 不会改变计划的时区。

下表列出各预设的默认值。启动时可以单独修改天数，例如 `reme start config=default components.resource_store.screenshots.settings.ttl_days=1`。保留天数必须为正整数，设为 `null` 可关闭对应的到期检查。

| 数据 | 配置项 | 默认天数 |
| --- | --- | --- |
| 会话副本 | `components.resource_store.harness.settings.session_ttl_days` | 90 |
| 会话图片 | `components.resource_store.harness.settings.image_ttl_days` | 7 |
| 截图 | `components.resource_store.screenshots.settings.ttl_days` | 3 |

助手尚未处理的会话副本也会按期清理。关闭会话图片的独立到期检查后，图片仍会[随会话原文一起清理](./connector.md#retention)。

## 配置 Skill {#skills}

想让外部助手学会用 `reme`，见[接入你的 Agent](./quick_start_agent.md)。想让后台助手遵守团队整理规则，见 [Skill 配置](./skill_config.md)。只想限制能用哪些命令，见[服务与权限](./runtime.md)。

## 进阶设置

### 限制 Shell 和 Python 可用的命令 {#commands}

在文件系统的 `commands` 里写一次命令名，Shell 和 Python 就会共用这份白名单。例如，下面的配置允许两边使用 `cat`、`grep` 和 `rg`，也允许 Shell 通过 `python -c` 运行脚本。

```yaml
plugins:
  - file-system
components:
  file_system:
    default:
      settings:
        commands:
          - cat
          - grep
          - rg
          - python
```

省略 `commands` 会保留文件系统原有的命令列表，`commands: []` 禁用命令，但独立的 `reme python` 仍能做计算。`python` 和 `python3` 共用一项权限。要完全关闭 Python，见[只读服务示例](./runtime.md#reader)。

如果希望 Python 只能在项目目录中读取和搜索文件，把下面这段追加到同一份配置中。直接运行的 Shell 仍可使用上面列出的命令。

```yaml
jobs:
  python:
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

[提示词浏览器](https://reme.agentscope.io/zh/prompts)可以对照模板和渲染后的说明。`read_inbox` 按[收件箱类型](./context_agent.md#inbox)选择会话或消息格式，工具仍单独校验权限。

## 配置 Agent 的系统提示词和工具

<a id="session-owner"></a><a id="读取回复"></a>

普通助手在 `components.agent_wrapper.<名称>.settings` 中配置 `base_system_prompt` 和 `job_tools`。后台记忆助手在自己的 `settings.job_tools` 中声明工具，通过 `refs.agent_wrapper` 选择模型后端。完整示例见 [AgentWrapper](./agent_wrapper.md#role)，包括[续聊归属](./agent_wrapper.md#session-owner)和[读取回复](./agent_wrapper.md#reply)。
