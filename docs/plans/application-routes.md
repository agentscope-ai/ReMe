# ReMe 重构计划

**实现与验收记录 · 基于主仓库 `main` 的 `c325c8a1`**

普通 Python 应用可以只用 `reme_app` 启动服务、调用 Agent、把自己的 Job 授予 Agent。ReMe 在此基础上提供两个内置插件。只需要文件系统的应用可以单独使用 `file-system`。需要采集和整理记忆时，再选择 `context` 和相应的应用预设。

**设计原则**　让正常用法尽量简单。能通过接口和调用约定表达的规则，先用约定。增加运行时检查前，先说明它能防止哪种实际问题，例如越权、数据丢失或并发写入冲突。

**设计约束**　只交付一套目标接口、目录和配置。无旧入口、兼容别名、双读双写、旧配置转换或数据迁移。验收使用全新工作区，同一版本的关闭、重开、任务取消与会话恢复必须可靠。这个计划不包含清理用户数据的操作。

| 设计问题 | 决策 |
| --- | --- |
| [框架边界](#1-目标架构) | 应用依赖框架，框架可以脱离 ReMe 业务运行 |
| [Agent 调用](#2-agentwrapper) | Wrapper 管模型调用和原生会话。应用决定角色、文件权限和工具范围 |
| [调用者身份](#3-工具调用与身份) | 每轮显式绑定调用者，跨线程回调也遵守原授权 |
| [双向通信](#4-http-与-websocket) | HTTP、SSE、WebSocket、CLI 和 MCP 共用 Job 执行路径 |
| [插件和配置](#5-两个插件与应用预设) | 两个插件提供实现，应用预设选择实例、收件人、Job 和调度 |
| [执行顺序](#6-分步实施) | 按可独立验证的结果拆分，最后验证完整发行包 |

## 1 目标架构

```mermaid
flowchart TD
    Other["其他 Python 应用"] --> App["reme_app · 通用框架"]
    ReMe["ReMe · 应用与配置"] --> App
    ReMe --> Context["context · 采集与记忆"]
    ReMe --> FS["file-system · 文件与索引"]
    Context --> FS
    Context --> App
    FS --> App
```

箭头表示代码依赖。内置插件之间只有 `context → file-system` 一条依赖。外部插件继续按自己的入口注册，独立于这两个内置插件。

```text
app/src/                     Python 包 reme_app
├── core/                         Application、组件图、身份、事件、调度
│   ├── agent_environment.py      Agent 时区和子进程环境
│   ├── agent_sessions.py         会话归属与存储
│   └── agent_tools.py            本轮工具绑定
├── config/  plugin/              计划编译、配置校验、实现注册
├── jobs/  steps/  task/          Job 执行、Step 编排、受管 Task
├── services/  daemon/            HTTP、SSE、WebSocket、CLI、MCP、进程管理
├── components/
│   ├── agent_wrapper/            公共接口与 Codex、Claude Code、AgentScope
│   ├── codex_app_server/         Codex 进程、连接、线程和回调
│   ├── as_llm/                   AgentScope 模型后端
│   └── anthropic_relay/          可选的 Claude Code 服务适配
├── schema/agent.py               回复、事件、用量、收集与回放
└── utils/                        通用模板、时间与并发工具

reme/
├── core/
│   ├── application/              应用组装、配置与组件和步骤基类
│   ├── schema/                   路径、错误和传输协议
│   ├── services/                 CLI、HTTP、MCP 和工具结果呈现
│   ├── tools/                    工具绑定、批次身份与调用授权
│   └── workspace/                工作区目录、独占锁与内置 Skill 加载
├── builtin/
│   ├── config/                   三份应用预设
│   └── skills/                   ReMe 内置 Skill
└── plugins/
    ├── file_system/              plugin.yaml、存储、索引、文件操作
    └── context/                  plugin.yaml、采集器、收件箱、记忆助手
```

### 框架的准入条件

- **应用可独立运行。** `reme_app` 内部不导入 `reme.core` 或 `reme.plugins`。任何具体业务名、`remefs://`、Skill 文案和模型选型都不能成为框架默认行为。框架使用独立的 `reme-app` 发行包。
- **每种职责只有一个入口。** Job 定义能力和可见性，Step 组织一次执行，Component 复用资源。跨请求状态放组件，调用者和授权随本次执行传递。沿用现有 Task、事件与调度机制。
- **按资源归属管理状态。** 同一应用内访问相同文件的组件需要协调写入。会话内容由各 SDK 的持久化机制管理。Wrapper 返回本次调用的 Token 用量，业务方按需汇总。连接和调用者不能写进共享字典。
- **业务规则就近实现。** ReMe 负责独占工作区、目录约束、服务展示和工具适配。File System 负责文件权限。Context 负责采集、任务模板、Skill、提醒和记忆整理。应用自己的任务并发、前后台调度和交互协议留在应用仓库。

### 组件构造

框架与插件的组件都继承 [BaseComponent](../../app/src/components/base.py) 的构造函数。四个参数都按名称传入，按需填写。每个组件通过 `settings_model` 和 `Ref` 声明自己需要的配置和依赖。

| 参数 | 应用托管 | Python 独立创建 |
| --- | --- | --- |
| `name` | 配置中的实例名 | 默认取组件声明的名字或类名 |
| `backend` | 宿主据此选择实现类 | 调用方已选定类，通常沿用默认标识 |
| `settings` | 配置字段 | 字典或对应的 Settings 实例 |
| `refs` | 宿主把实例名解析为组件 | 传入已启动的组件，多项依赖传列表 |

```python
agent = CodexAgentWrapper(
    settings={"model": "qwen4-35b-a3b", "effort": "xhigh"},
    refs={"app_server": server},
)
```

子类在 `_init()` 中读取校验后的配置，在 `_start()` 中使用依赖。传入的服务由调用方关闭。独立组件通过 `Ref.default_factory` 自建的服务随组件关闭。见[可运行示例](../../app/README_ZH.md#独立使用组件)。

构造规则只适用于组件。每次执行的请求、调用者和授权留在运行上下文中。

## 2 AgentWrapper

使用者只需选择后端、配置资源和工具。以下例子声明一个本地应用，它没有启用 ReMe 业务插件。

```yaml
plugins: []
components:
  codex_app_server:
    shared:
      backend: sdk
      settings:
        api_key: ${LLM_API_KEY}
        base_url: ${LLM_BASE_URL}
  agent_wrapper:
    assistant:
      backend: codex
      refs:
        app_server: shared
      settings:
        model: ${LLM_MODEL_NAME}
        base_system_prompt: 根据状态检查结果简短回答。
        native_tools: false
        job_tools:
          - health_check
```

```python
import asyncio

from reme_app import Application


async def main():
    async with Application(config="assistant.yaml") as app:
        agent = await app.component("agent_wrapper", "assistant")
        reply = await agent.reply("服务现在可用吗？")
        if reply["status"] == "completed":
            print(reply["result"])


asyncio.run(main())
```

### 2.1 生命周期与依赖

| 后端 | 依赖 | 资源归属 |
| --- | --- | --- |
| `codex` | `codex_app_server` | 每个 Application 创建自己的服务。多个 Wrapper 通过 `refs.app_server` 共享同一应用内的服务。默认用原 Wrapper 续聊，服务按会话 ID 串行执行，不额外校验 Wrapper 名称 |
| `claude_code` | 可选 `anthropic_relay` | 每个 Wrapper 独立管理会话，写入同一目标时串行执行，按需启动中继 |
| `agentscope` | `as_llm` | 按配置创建模型客户端，每个 Wrapper 独立管理会话目录、单文件大小上限和过期清理 |

1. **只加载选中的 SDK。** [后端注册](../../app/src/config/plan.py)会导入声明模块。声明保持轻量，SDK 相关类型和实现延迟到选中后端时加载。预检发现依赖缺失时指明组件和缺失包。计划恢复与首次编译使用相同的后端解析规则。仅延迟创建组件无法解决导入耦合。
2. **使用明确引用。** 配置中 `backend` 指向实现，`refs` 指向实例。同一类型的实例名在应用内唯一。每个 Application 维护自己的[组件图](../../app/src/core/component_graph.py)，按启动的逆序关闭自己创建的组件。托管服务的 `daemon_client` 由[工作进程](../../app/src/daemon/worker.py)单独传入并关闭。取消一次请求不关闭共享 App Server。
3. **默认值归组件。** 普通宿主提供工作区路径和语言。Agent 组件按需解析会话目录、子进程环境和时区。未配置时使用应用工作区内的独立目录、本机时区和空的额外环境覆盖。显式配置优先。子进程配置不能污染全局环境。
4. **保留两种使用场景。** 应用托管时由组件图解析 `Ref`，单独使用时由调用方明确传入依赖。统一使用 `settings` 配置参数。没有宿主 Job 注册表时，声明 `job_tools` 应直接报错。

### 2.2 模型输入、输出与会话

- **Prompt**　通用 [PromptHandler](../../app/src/utils/prompt.py) 负责模板加载、继承、变量渲染和语言选择。ReMe 在组装助手时确定系统角色。每次调用把任务正文作为用户消息，把本批次输入说明和 Skill 目录放进 `read_inbox` 的工具说明。框架内的代码、模板和默认示例都不读取 ReMe Skill。
- **会话**　根据后端支持范围提供创建、继续、分叉、释放和中断。相同原生会话不能被另一个应用或用户凭 ID 接管。恢复前检查归属和工具授权。Codex 对已保存的工具声明[进行一致性检查](../../app/src/components/codex_app_server/sdk.py)。不一致就明确失败，保留原会话。持久会话在会话目录内的 `.owners` 中记录[归属](../../app/src/core/agent_sessions.py)，按应用名、工作区和 `Caller.subject` 校验。缺少归属记录时拒绝恢复。
- **结果**　`reply()` 收集同一次 `reply_stream()`，不重复调用模型。保留 `AgentReply`、`AgentOutcome`、`TokenUsage` 和事件回放。正常收尾只产生一个 `reply_end`。异常、取消和模型失败分别表达，未收到终态不能计为成功。每轮用量只记一次。
- **传输**　[Job 流](../../app/src/schema/job.py) 的 `data/done` 表达请求传输状态，[Agent 流](../../app/src/schema/agent.py) 表达模型和工具执行状态。二者使用独立命名空间。应用通过 `ctx.emit()` 转发需要展示的事件，不向外部原样发送内部诊断或授权信息。

## 3 工具调用与身份

**在提交模型请求前绑定身份。** [Codex 回调](../../app/src/components/codex_app_server/sdk.py)从 SDK 线程回到事件循环时，当前上下文可能已经不含发起人。[绑定工具](../../app/src/core/agent_tools.py)保存原 Caller，执行时显式传给 Job，并在返回或异常后恢复上下文。绑定只在当前轮次有效。

```text
外部请求 → 认证 → 公开 Job → Step → Wrapper
                                    │
                          本轮调用者、工具、固定参数
                                    ↓
模型请求工具 → 核对本轮授权 → 已绑定的 Job → Step → 组件
```

### 3.1 三次授权各管一件事

| 检查 | 依据 | 失败行为 |
| --- | --- | --- |
| 外部请求可以直接调用吗 | 可信 Caller、`enabled`、`expose` 与协议规则 | 隐藏、禁用、未知的 Job 对外不可见 |
| 本轮 Agent 可以使用吗 | 应用显式选择的 `job_tools`，解析到具体 Job 并再次检查启用状态 | 拒绝名单外工具、伪造私有字段和覆盖固定参数 |
| 这次调用可以操作哪些对象 | 应用核验会话、所有者、任务与资源权限 | 超出授权范围时拒绝，不能扩大权限重试 |

公开 Job 不会自动加入工具集。内部 Job 只有获得本轮明确授权才可作为工具使用。工具内部再通过普通 `app.call()` 发起的调用，继续按最初 Caller 检查可见性。

### 3.2 初始化时确定能力，每轮绑定授权

[Context 插件](../../reme/plugins/context/components/agent/configuration.py)为每个助手配置独立的 Wrapper，固定系统角色、工具名单和隔离策略。多个 Wrapper 可以引用同一个 Codex 服务。后台助手每批开启新会话并关闭原生工具。

调用方使用 [`reply()` 或 `reply_stream()`](../../app/src/components/agent_wrapper/base.py)，只传任务和运行上下文。本轮路径授权只能收窄配置的权限。三个 SDK 用同一个 [BoundTool](../../app/src/core/agent_tools.py) 生成工具声明并执行回调。

- 进入 SDK 前捕获可信 Caller、获准的 Job、固定参数和本轮有效期。模型只看见允许填写的参数。服务令牌、私有字段和授权对象不进入 Prompt。
- Codex 按服务实例、`threadId` 和 `turnId` 核对回调。尚未确认本轮 ID 时拒绝执行工具。缺少关联、已经取消或来自旧轮的调用均拒绝。共享线程和进程不共享授权。
- 工具执行时显式传递 Caller，执行后在 `finally` 中恢复。正常结束、失败、取消都要撤销本轮授权。需要断连后继续的工作由应用明确持有，继续受原授权限制。不能通过回退到 SDK 身份恢复调用。
- 服务凭据只区分服务身份。同一令牌下的两条连接仍须分别核对会话和资源归属。取消只影响目标调用。工具已经产生外部效果时，未知结果不可自动重放。

### 3.3 业务扩展只留一个入口

应用覆写 [`Application.bind_agent_tool(tool)`](../../app/src/core/application.py)，默认直接返回本轮的 `BoundTool`。应用可以用 `dataclasses.replace` 定制说明、输入 Schema 或异步处理函数。`tool.invoke()` 先检查授权和参数，再将原始 Job 回调与合并后的参数传给处理函数。[ReMe](../../reme/core/tools/binding.py) 在这里应用路径与批次限制，处理文件传输和结果展示。即使处理期间需要等待，执行原始 Job 前框架仍会再检查授权。三个 SDK 共用这一入口。

| ReMe 专属行为 | 实现位置 |
| --- | --- |
| `read_inbox` 动态说明、批次有效期 | Context 在本轮绑定时提供阅读说明，收件箱确认时复核所选轮次的原文 |
| 允许的路径、传输目录、图片读取、Shell/Python 输出 | File System 与 ReMe 工具适配。传输也调用同一个已绑定函数。以 ReMe 顶层 `transfer_dirs` 为每个 Wrapper 指定本机绝对目录，并在 `job_tools` 中分别授予上传或下载权限 |
| 模型工具参数修正 | ReMe 在本次工具调用范围内设置并恢复 [`_agent_tool`](../../reme/core/tools/scope.py)。仅对声明需要数组的字段处理，普通 HTTP、CLI、MCP 参数仍严格校验 |
| Skill 发现、加载、按需读取与注入 | [LocalSkillCatalog](../../reme/plugins/context/components/skill_catalog/local.py) 管理 `skill_roots`，按助手配置选择内置或自定义 Skill。Shell 通过通用的临时只读文件机制读取本批文件 |

助手与普通调用共用 ReMeFS 的权限规则。应用、Job 或 Step 与调用方的 `allowed_paths` 取交集。空集合代表无权访问。保留 `RemeUri` 校验、路径解析和文件系统实际读写检查。禁止在通用 Wrapper 中导入 `TransferTool`、识别特定文件 Job 或直接操作 ReMeFS。

## 4 HTTP 与 WebSocket

普通调用使用 `POST /jobs/{job_name}`，单向进度使用 SSE。需要固定路径或一条连接内多次双向收发时，应用通过同一个钩子登记 HTTP 和 WebSocket。没有自定义路由的应用不增加端口或额外服务。

### 4.1 注册接口

```python
from starlette.responses import JSONResponse

from reme_app import Application


class ExampleApp(Application):
    app_name = "example"

    @classmethod
    def register_routes(cls, routes):
        routes.http("GET", "/api/ready", cls.ready)
        routes.websocket("/api/status", cls.status_socket)

    async def ready(self, request):
        result = await self.call("health_check")
        ready = result.success and result.answer["ready"]
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    async def status_socket(self, socket):
        await socket.accept()
        async for _ in socket.iter_text():
            result = await self.call("health_check")
            await socket.send_json({"ready": result.success and result.answer["ready"]})
```

示例只执行快速状态检查。HTTP、WebSocket 和内置入口都调用同一 [health_check Job](../../app/src/builtin/config/default.yaml)。路由负责收发和格式转换。业务参数由 Job 校验。心跳、音频分片等传输细节无需逐包创建 Job。

### 4.2 从启动到关闭

| 阶段 | 框架负责 | 应用负责 |
| --- | --- | --- |
| 声明 | `register_routes` 默认空实现。计划预检检查方法、固定路径、重复注册和可用的 WS 后端 | 类方法只登记未绑定的异步实例方法，声明期间不访问网络或启动组件 |
| 启动 | [HttpService](../../app/src/services/http.py) 绑定本次应用实例，复用 lifespan。自定义路由排在静态站点兜底之前 | 资源交给组件管理，按依赖顺序启动 |
| 握手 | [Access](../../app/src/services/auth.py) 按真实协议认证。HTTP 失败返回 401，WS 在接受前拒绝。绑定 Caller 覆盖整个 ASGI 响应、流与消息循环 | 有浏览器入口时验证来源。限制帧大小、消息类型、并发与会话归属 |
| 运行 | 普通调用走 `self.call()`，流式调用走 `self.stream()`。复用可见性、执行记录、取消和停止接单检查 | 只选择明确允许的 Job。长任务与读取循环分开，保证运行中能接收打断消息。并发写入通过一个写循环和有界队列处理 |
| 断开 | 保证恢复调用者上下文。复用[流式取消策略](../../app/src/jobs/stream.py) | 在 `finally` 中关闭迭代器，取消并等待连接拥有的任务。明确脱离连接继续的任务归谁管理 |
| 停止 | 停止接受新请求和握手，结束长连接，收回执行并逆序关闭组件 | 不把已断连等同于外部操作已停止。慢客户端达到上限后按应用协议合并进度或断开 |

- 固定地址限 `/api/` 前缀，HTTP 按方法和路径判重，包含 GET 隐含的 HEAD。WS 单独按路径判重。保留 `/jobs`、MCP 和静态站点。路由声明不会自动发布成其他协议的工具。
- 使用现有服务凭据规则。配置令牌时使用 Bearer。Web 管理页面 Basic 登录仅适用于已有范围。协议和 Caller 不接受外部消息指定。请求结束后恢复上下文，禁止改写共享的 `app.scope`。
- 类方法允许[新服务计划预检](../../app/src/daemon/supervisor.py)在旧 worker 下线前发现错误。只保存[可序列化声明](../../app/src/config/routes.py)，恢复时重新核对。[服务层](../../app/src/services/routes.py)在启动时绑定实例。导入框架核心无需加载 Web 服务。
- [受管 worker](../../app/src/daemon/worker.py) 的首次心跳同时约束 HTTP 和 WS，不能阻塞 lifespan。首次心跳失败时结束等待。停止接单后旧连接也不能启动新的业务 Job。
- 关闭流程共用一个总截止时间，给组件收尾留出时间，避免 [worker 和外层进程](../../app/src/daemon/service_manager.py)各自用满同一个超时。超时记录未确认操作。服务重启通过具备[回执确认](../../app/src/services/restart.py)的内置入口完成，自定义入口在预约之前拒绝重启。

## 5 两个插件与应用预设

### 5.1 两个插件各自负责什么

| 插件 | 实现 | 最小启动行为 |
| --- | --- | --- |
| `file-system` | 存储、文件操作、Shell、Python、上传下载、关键词与标签索引、关系图、摘要查询 | 可单独启动，加载自身 Job 和索引维护任务。读已有摘要无需加载 Context |
| `context` | Connector、Resource Store、Inbox、Harness、截图、ContextAgent、Skill Catalog、提醒及三个记忆助手 | 声明 `requires: [file-system]` 和实现。仅注册 Context 不启动监听、截图或模型进程 |

[LocalStorage](../../reme/plugins/file_system/components/storage/local.py) 通过 `Ref` 依赖插件内部的 `LocalWorkspace`。同一应用或独立任务中的本地挂载共用工作区锁和写入协调状态。组件图自动创建依赖，无需 YAML 配置。每次 Job 的执行信息由本次调用持有。

[Python 入口组](../../pyproject.toml)只登记这两个内置插件。单个采集器或助手无需自己的入口、依赖声明和插件清单。

**框架、应用与插件按职责组织目录。** `components/` 放可复用能力，`steps/` 放 Job 的执行入口，`schema/` 放共享数据结构。只有一个模块使用的参数和辅助函数留在使用处。按需创建目录。

定义一类组件时，使用 `components/<类型>/base.py` 描述依赖和公共接口。同目录至少有一个具体实现，可直接继承或通过专用基类继承。只有一个后端时也沿用这个结构。举例来说，[BaseSkillCatalog](../../reme/plugins/context/components/skill_catalog/base.py) 声明如何选取 Skill，[LocalSkillCatalog](../../reme/plugins/context/components/skill_catalog/local.py) 负责加载内置和自定义文件。插件扩展已有组件类型时直接继承已有的基类。[插件清单](../../reme/plugins/context/plugin.yaml) 只列出定义了注册实现的模块。

```text
reme/plugins/context/
├── plugin.yaml
├── components/
│   ├── agent/           BaseAgent、Remy、后台助手与同名 Prompt 模板
│   ├── connector/       采集器接口、Harness 监听和截图采集
│   ├── inbox/           各助手持有的收件箱
│   ├── resource_store/  采集结果的保存与过期清理
│   └── skill_catalog/   Skill 选择接口和本地实现
├── steps/               采集、读取、执行、管理、提醒和清理
└── schema/              投递、消息、提醒和会话标识
```

### 5.2 预设决定运行内容

[内置启动目录](../../reme/builtin/config/) 只提供三个入口。用一份完整配置说明 ReMe 会启动哪些能力，切换模型时只改模型组件。插件清单负责注册实现，Agent 旁的 YAML 负责提示词。

| 启动入口 | 模型与依赖 |
| --- | --- |
| [default](../../reme/builtin/config/default.yaml) | 默认使用 Codex 和本应用的 Codex App Server |
| [default_as](../../reme/builtin/config/default_as.yaml) | 继承 `default`，移除 Codex 服务，选择 AgentScope 和 `as_llm` |
| [default_cc](../../reme/builtin/config/default_cc.yaml) | 继承 `default`，移除 Codex 服务，选择 Claude Code |

三份配置都包含 Remy、Memory、Dream、Project 和 Skill 目录。本机会话采集默认开启 Codex 和 Claude Code，关闭 OpenClaw 和 Hermes。截图采集默认关闭，清理任务独立运行。只有显式开启 `jobs.capture_screen.enabled` 才会采集屏幕。

[加载器](../../app/src/config/loader.py) 按 `extends` 的顺序合并，组件的后端改变时[替换原来的参数和引用](../../app/src/config/plan.py)。例如 `default_as` 中的 `codex_app_server.default: null` 删除继承的服务实例。每个采集器的 `refs.recipients` 都明确列出收件人，覆盖时整份列表替换，避免向未指定的 Agent 投递。

[ReMe 的默认选择](../../reme/core/application/host.py) 支持直接指定插件。显式传入 `plugins` 且未指定 `config` 时，跳过内置部署。

| 需要的能力 | 启动方式 |
| --- | --- |
| 只运行框架 | `ReMe(plugins=[])` |
| 文件系统与索引 | `ReMe(plugins=["file-system"])` |
| 注册 Context 与文件系统，自己声明实例 | `ReMe(plugins=["context"])` |
| 单助手、仅采集或其他组合 | 用自己的 YAML 选择插件、实例、Job 和调度。参见[自定义部署测试](../../tests/unit/test_context_presets.py) |
| 独立 Auto Finance | `reme start config=plugins/auto-finance/finance.yaml` 使用[插件自己的部署文件](../../plugins/auto-finance/finance.yaml)，只保留财经助手和 Remy，不采集本地会话或截图 |

- **命名规则。** 配置、调用和覆盖都用短名。实现按类型注册，组件实例按类型命名，Job 和调度各自命名。比如 `agent_wrapper` 和 `as_llm` 可以各有一个 `default`。两个插件声明同名 Job 时，应用在启动前报错。工具授权和调度状态保留[声明来源](../../app/src/config/plan.py)。单项 `help` 的 `name` 用于调用，`full_name` 标明归属。
- **配置选择。** YAML 各层选择的插件按顺序合并，显式 `plugins=` 替换入口列表。更换完整部署使用 `config=`。预设引用缺失实现时预检报错，并指出来源和字段。不能仅靠 `enabled: false` 省掉依赖，因为[配置图仍会检查引用](../../app/src/core/dependencies.py)。
- **调度命名。** 三个整理任务分别使用 `record_memory`、`record_dream`、`record_project`。每个调度有独立 Job、触发条件、合并窗口和暂停状态。事件负责唤醒，未确认的 Inbox 数据决定是否还有工作。
- **管理权限。** `manage_agent` 管助手，`manage_project` 管项目绑定。各自检查可见性和允许操作的范围。提醒收取与发出也独立授权。

### 5.3 采集与整理如何衔接

```text
会话记录 → Harness 采集器 → 资源存储 → 接收助手持有的 Inbox
                                       ↓
                               对应的整理 Job
                                       ↓
                ContextAgent → AgentWrapper → 已授权的文件 Job
                                       ↓
                       校验本批输入和结果 → 确认已处理
```

1. 采集器使用已有 [`refs.recipients`](../../reme/plugins/context/components/connector/harness/base.py) 作为投递名单。由宿主显式配置，每个来源单独授权。列表覆盖时整体替换，不推断插件前缀，不自动向新插件投递。空名单允许只采集。截图不自动进入会话收件箱。
2. 每个后台助手有独立收件箱、角色、工具集和记忆目录。[提示词指导阅读、引用和写入位置](architecture-review.md#32-file-system-与-context-解耦)。文件工具沿用 ReMeFS 权限，文件变更后按现有规则更新索引或使索引失效。漏读或输出截断不触发重试。模型返回 `completed` 后，收件箱在确认时复核所选轮次的原文。来源变更会阻止确认，已完成的文件改动保留。中断或取件时暂时无法读取输入的批次保留待办。
3. 资源副本到期后由清理任务回收，待办不延长保留期。收件箱在取件时丢弃失效引用，不记为已处理。整批原文失效时跳过模型调用。仅图片失效时仍处理原文。见[资源保留决策](architecture-review.md#21-已决定按保留期清理资源)。

### 5.4 Remy 和后台助手

[BaseAgent](../../reme/plugins/context/components/agent/base.py) 给每个助手创建业务目录和收件箱。`settings.inbox` 设置后台助手的批次参数。采集器的 `refs.recipients` 直接指向后台助手。单个领域消息采集器使用 `refs.recipient`。原来的独立 Inbox 配置和按同名助手反查目录的逻辑已删除。

[RemyAgent](../../reme/plugins/context/components/agent/remy.py) 只持有提醒收件箱。它和后台 ContextAgent 共用 BaseAgent，不加载模型、Skill 或批次处理逻辑。外部助手使用 `reminder_inbox` 读提醒，处理完成后按 ID 执行 `mark_read`。后台任务完成不会代替外部助手确认提醒。见 [Topic 5.1](architecture-review.md#33-组装时解析依赖运行时使用解析结果)。

## 6 分步实施

实施时将调用方、配置、测试和中英文使用说明一起更新。下表列出各项改动对应的验收条件。

| 顺序 | 交付内容 | 验收条件 |
| --- | --- | --- |
| 1. 身份与工具 | 固定 Caller、可用 Job、参数和有效期。增加跨线程回归用例 | 两个 WS 和一个 HTTP 并发，身份和参数逐项匹配。隐藏 Job 外部不可直调，已授权工具可用。取消一轮后旧回调失败，其他连接继续 |
| 2. 框架独立 | 实现 Wrapper、SDK 服务、Agent 协议、模板、会话与单次调用用量，完成业务适配 | 独立安装 `reme-app` 的临时环境能运行普通应用和 Codex 测试。禁止导入业务模块。各后端按需加载、恢复、分叉和取消。无宿主和多宿主分别检查 |
| 3. 服务路由 | 声明、预检、认证、ASGI 身份、双向收发、关闭与受管重启 | 未声明路由时基本服务正常。错误凭据被拒绝，冲突在旧服务停机前报错。长任务可打断。首个心跳失败、空闲连接和慢客户端都能退出 |
| 4. 两个插件 | 收敛入口、组件目录、后端名、应用预设与收件人配置 | 只登记两个内置插件。文件系统和只采集的自定义配置不启动模型。三份预设只加载选中的后端。确认受管和嵌入两种计划可编译、恢复 |
| 5. 业务与发行 | 核对文件权限、外部插件边界、记忆质量、打包资源和开发文档 | 模型输入和普通请求分开验证。干净环境可加载公开入口与 YAML。外部插件依赖 Context 时不会自动收到其他来源的数据 |

### 最终验收清单

- [x] **导入隔离**　在新 Python 进程中分别验证空应用、只用 Codex、只用 File System 三种情况。校验实际导入的包和启动的进程。SDK 缺失只影响选择它的配置。
- [x] **协议与授权**　验证普通回复、流式回复、工具文本和图片、失败、取消、单次计费统计。检查固定参数不可覆盖，工具隐藏字段不会进入客户端参数。相同线程的下一轮不能继承已失效的授权。
- [x] **服务生命周期**　真实握手覆盖并发、重连、慢消费者和断开。分别验证 `cancel_on_disconnect` 的两个取值。HTTP、SSE、CLI、MCP、Web 静态资源和受管重启均有独立用例。
- [x] **配置与任务**　逐项检查最终后端、引用、公开 Job、MCP 工具、投递名单、定时任务归属。重复名称和缺失依赖在启动前失败。验证暂停后重启仍保持暂停，禁用截图不会触发采集。
- [x] **业务正确性**　使用真实 Job 检查目录权限交集、传输授权、隔离的收件箱、未读资源到期清理、失效待办跳过、重复投递、同版本重启以及会话、项目、全局三个目录的写入。独立的模型记忆质量评估见[记忆可靠性计划](qwen-codex-reliability.md)。
- [x] **交付**　同步 Python 入口、打包资源、配置示例、CLI 帮助、`AGENTS.md` 和中英文文档。按[仓库测试约定](../../AGENTS.md#test-cost)在行为所属的最小层测试，真实集成覆盖组件组合与权限。wheel 在仓库外验证打包与公开入口。

## 7 验证记录

下表记录本地验收结果。模型请求使用本机模拟服务，数据写入临时工作区。没有调用线上模型，也没有处理用户现有的会话数据。

| 场景 | 实际检查 |
| --- | --- |
| [独立框架](../../tests/integration/test_codex_tool_scope.py) | 在独立进程中导入 `reme_app`，检查未加载 ReMe 应用模块。使用真实 Codex SDK 运行应用托管和独立 Wrapper 两种调用，均收到完整回复。全程未导入业务插件、Claude Code 或 AgentScope |
| [调用者与取消](../../tests/integration/test_codex_tool_scope.py) | 两条 WebSocket 和一次 HTTP 并发共享 Codex 进程。原实现保留身份 0/3，重构后 3/3。验证跨轮次复用、拒绝其他调用者、拒绝过期回调，以及中断一个调用后继续使用共享进程 |
| [路由](../../app/tests/unit/test_routes.py)与[受管重启](../../app/tests/integration/test_route_restart.py) | 真实连接覆盖认证、断开、两种取消策略、慢客户端和重启。在旧 worker 已停止接单的窗口，状态探测可收到 503，等待新 worker 就绪后再检查任务归属 |
| [配置与打包](../../tests/packaging/check_wheel.py) | 在仓库外安装 wheel，检查三份预设、插件独立运行和缺少可选 SDK 时的提示。三个后端各验证嵌入、受管两种模式，六份计划均可编译和恢复。文件服务通过独立安装的 CLI 返回版本号 |
| 外部插件 | 单独安装 Auto Finance，验证独立运行、组合运行和真实 Job 调用。未将其注册到 ReMe 的入口列表 |
| 文档 | 两种语言均检查桌面和窄屏的侧边栏、搜索与 Markdown 复制，复制内容与页面的 `llms.txt` 一致 |

### 架构评审后的回归结果

- 主仓库全量运行 1,308 项，1,306 项通过，2 项失败。另有 32 项子测试通过。两项失败都出现在提醒写入成功、最近已读索引重建失败时，记录警告访问了收件箱上已移除的日志属性。
- [索引更新](../../reme/plugins/context/components/inbox/reminder_archive.py)改用文件系统已有的日志对象。修复后复测[提醒恢复](../../tests/unit/test_reminder_recovery.py)全部 16 项，均通过，包含本地文件和 SQLite 上的两个失败用例。未重复运行主仓库全量套件。
- 独立框架 255 项、Auto Finance 61 项、提交前检查 8 项均通过。重新打包后，在仓库外验证安装、六份运行计划和中英文[邮件插件示例](../zh/plugins/domain_context_agent.md#verify)。
- 文档站通过 45 项测试，构建验证 144 份产物。Vite 提示部分压缩后的分块超过 500 kB。

在 ReMe 仓库内使用 `.venv/bin/reme config check config=default` 可以检查装配结果。若共享 Python 环境也安装了其他工作副本，请用仓库内的解释器运行。

保留以下命令复查仓库。最小安装的 wheel 单独执行 [打包检查](../../tests/packaging/check_wheel.py)。

```bash
pre-commit run --all-files
python -m pytest app/tests -q --durations=20
python -m pytest tests/unit tests/integration tests/docker -q --tb=short --durations=20
python -m pytest plugins/auto-finance/tests -q
```
