# ReMe 代码框架

## 1. 总览

**Application 组装组件和 Job。Job 按配置执行 Step，Step 使用组件。** HTTP 和 MCP 把 Job 发布给客户端，CLI 也能在本地直接执行同一个 Job。

<p align="center">
  <img src="../figure/framework-structure.svg" alt="ReMe 代码框架结构：CLI、Service、Application、Job、Step 与 Component" width="92%">
</p>

如果只想先运行和使用 ReMe，见 [快速开始](./quick_start.md)。workspace 文件语义见 [Memory as File](./memory_as_file.md)；检索、
自动记忆和主动读取的用户侧说明分别见 [Memory Search](./memory_search.md)、[Auto Memory](./auto_memory.md)、
[Auto Resource](./auto_resource.md)、[Auto Dream](./auto_dream.md) 和 [Proactive](./proactive.md)。

### 能力边界

ReMe v4 聚焦长期记忆：把对话和资源沉淀为 `daily/`，再整理到 `digest/`，并通过 CLI、HTTP、MCP 暴露写入、检索和主动读取能力。
单会话上下文窗口管理不属于 ReMe v4 的职责范围，例如对当前会话做压缩、摘要注入、工具输出裁剪，或提供独立 `/compact`
接口。需要这类能力时，应在上层 Agent 框架中处理；ReMe 只接收已经发生的对话、资源或文件变更，并把其中有长期价值的信息持久化。

```mermaid
flowchart LR
    CLI["reme CLI<br/>reme/reme.py"] --> Client["Client<br/>http / mcp"]
    Client --> Service["Service<br/>HTTP / MCP"]
    Service --> App["Application<br/>reme/core/application.py"]
    CLI -->|"start job=..."| App
    App --> Jobs["Jobs<br/>base / stream / background / cron"]
    Jobs --> Steps["Steps<br/>reme/steps/**"]
    Steps --> Ctx["RuntimeContext<br/>data + Response + stream queue"]
    Steps --> Components["Components<br/>file_system / index / search / agent"]
    Components --> Workspace["Workspace<br/>daily / digest / resource"]
```

核心分层：

| 层          | 主要目录                   | 职责                                                                      |
|-------------|----------------------------|---------------------------------------------------------------------------|
| CLI | `reme/reme.py`、`reme/services/cli/` | 分发启动、单次执行、远程调用和插件管理命令 |
| Service     | `reme/services/` | 把 Job 注册成 HTTP endpoint 或 MCP tool                                   |
| Application | `reme/core/application.py`      | 读取配置后的对象装配、依赖拓扑启动、关闭、Job 调用                        |
| Job         | `reme/jobs/`     | 编排一组 Step；决定同步、流式、后台、定时运行方式                         |
| Step        | `reme/steps/`              | 业务原子操作，例如读写文件、检索、索引、自进化                            |
| Component   | `reme/components/`         | 可复用基础设施，例如 file_system、file_graph、keyword_index、agent_wrapper |
| Schema      | `reme/schema/`             | `Request`、`Response`、`RemePath`、`FileNode`、配置模型等数据结构        |
| Config      | `reme/config/`             | 配置加载和命令行覆盖解析 |
| 内置资源 | `reme/builtin/` | 应用配置和智能体技能                                            |

## 2. 目录结构

```text
reme/
  __init__.py
  _version.py
  constants.py
  reme.py
  builtin/
    config/     file_system.yaml, default.yaml, studio.yaml, connector.yaml, _managed.yaml
    skills/     reme/, record-skill/, index-skill/, reminder_skill/ 及对应的 _zh 中文版
  components/   agent, client, file_system, index, location, search, speech, storage
  config/       arguments.py, environment.py, loader.py, start.py
  core/         application.py, component.py, context.py, dependencies.py, graph.py, history.py, job_scope.py, registry.py
  daemon/
  enumeration/
  jobs/         base.py, sequential.py, stream.py, background.py, cron.py
  plugin/       installed.py, manager.py, manifest.py, validation.py
  schema/
  services/     base.py, access.py, banner.py, cli/, http/, mcp/
  steps/        base_step.py, agent/, file_system/, index/, location/, search/, speech.py, system/
  utils/
```

`reme.py` 处理命令，`config/` 解析参数、环境变量和配置。`default.yaml` 和 `connector.yaml` 分别继承 `file_system.yaml`，`studio.yaml` 继承 `default.yaml`。服务按配置开放 Job，Job 编排 Step，Step 调用组件。进程发现和受管重启归 `daemon/`。

应用启动时锁定工作区。默认 FileSystem 通过所选存储准备工作区目录。索引从源文件重建。

## 3. 启动与调用链

### 3.1 CLI

入口是 `reme/reme.py::main()`：

```mermaid
flowchart LR
    A["main()"] --> B{action}
    B -->|plugins| C["plugin_cli()"]
    B -->|start| D["start_application()"]
    D -->|"job=..."| E["run_local()"]
    D -->|http| F["run_supervised() → managed_server()"]
    D -->|"MCP / plugin"| G["create_service(app).serve(app)"]
    B -->|find_reme| H["cli_find_reme()"]
    B -->|mcp| I["serve_stdio()"]
    B -->|远程调用| J["call_server() → Client"]
```

在一个终端启动服务并保持运行；省略 `config` 时使用默认配置：

```bash
reme start
```

在另一个终端通过已启动的服务调用 Job：

```bash
reme version
reme search query="memory" limit=5
reme search query="memory" backend=mcp
```

配置解析支持：

| 能力         | 源码                    | 说明                                              |
|--------------|-------------------------|---------------------------------------------------|
| 默认配置     | `resolve_app_config()`  | 未指定 `config` 时加载 `reme/builtin/config/default.yaml` |
| 指定配置     | `config=<name-or-path>` | 可传内置配置名或 YAML/JSON 文件路径               |
| dot notation | `parse_dot_notation()`  | 例如 `service.port=8181`                          |
| 环境变量     | `_expand_env_vars()`    | 支持 `${VAR}` 和 `${VAR:-default}`                |
| 值转换       | `_convert_value()`      | bool、int、float、JSON list/dict/null 会自动转换  |

### 3.2 Service

`create_service(app)` 从应用自己的注册表选择服务。HTTP 和 MCP 在启动监听前注册 Job。服务启动和停止时，分别进入和退出应用的异步上下文。

可通过可选的 `service.jobs` 列表将 HTTP 或 MCP 仅暴露给指定 Job。未配置时，所有 `enable_serve: true` 的 Job
仍可被暴露；配置为空列表时不暴露任何 Job。该白名单不会覆盖 `enable_serve: false`。配置该列表后，缺失、禁用、不受支持或无效的已选
Job 会导致服务启动失败。

```mermaid
flowchart LR
    A["create_service(app)"] --> B["build_service(app)"]
    B --> C["add_jobs(app)"]
    C --> D["visible_jobs(app.context)"]
    D --> E["add_job(job)"]
    E --> F["HTTP / MCP"]
    F --> G["lifespan → async with app"]
```

设置 `enable_tool: false` 可以保留 Job 的 HTTP 接口，同时从 MCP 和内置 Agent 的工具列表中移除它。下表假设 `enable_tool: true`。

| Job 类型 | HTTP | MCP |
| --- | --- | --- |
| 普通 JSON 请求 | `POST /<job.name>` 返回 `Response` | 注册为工具 |
| 流式请求 | 用 SSE 发送片段和结束标记 | 跳过 |
| `upload` 和 `download` | 专用路由传输字节 | [本地 stdio 工具](./services.md#file-transfers)传入本机路径和 ReMe URI |
| 显式开启 `enable_serve` 的 Cron Job | 每次 POST 运行一个阶段 | 注册带 `phase` 参数的工具 |
| 后台、禁用或私有 Job | 不发布为通用接口 | 跳过 |

配置 `service.web_enabled=true` 可以挂载 Studio。可用 `service.web_static_dir` 或 `REME_WEB_STATIC_DIR` 指定资源目录，也可以通过 `web` 安装 Studio。缺失静态资源时 Job API 仍可用。

MCP 可以用 `injected_job_kwargs` 注入调用方不能覆盖的参数。设置 `tool_error_on_failure: true` 后，失败的 `Response` 会作为工具错误返回。

## 4. Registry 与依赖注入

### 4.1 全局注册表 R

ReMe 使用进程级单例 `R = ComponentRegistry()`。所有组件、Job、Step 都通过 `@R.register("name")` 注册。

```python
from ...core.registry import R


@R.register("version_step")
class VersionStep(BaseStep):
    ...
```

注册表 key 是：

```text
(component_type, register_name) -> class
```

其中 `component_type` 来自类属性，例如：

| 类型      | 类属性                                                    |
|-----------|-----------------------------------------------------------|
| Step      | `BaseStep.component_type = ComponentEnum.STEP`            |
| Job       | `BaseJob.component_type = ComponentEnum.JOB`              |
| Service   | `BaseService.component_type = ComponentEnum.SERVICE`      |
| FileSystem | `BaseFileSystem.component_type = ComponentEnum.FILE_SYSTEM` |

所以同名 backend 在不同 component type 下可以共存。例如 `http` 同时可以是 service backend 和 client backend。

`ComponentEnum` 提供内置类型标识；已安装插件也可以用 `example.reranker` 这样的命名空间字符串声明新类型。自定义标识仅使用
小写字母和数字，并以 `.`、`_` 或 `-` 分隔。它们配置在 `components` 下，与内置组件参与相同的依赖排序和生命周期。

### 4.2 内置注册与插件注册

`reme/__init__.py` 按 `components → jobs → steps → services` 的顺序导入内置实现，调用 `R.freeze()` 冻结模板。每个 `Application` 有自己的可写副本。
运行期代码通过当前 Application 的注册表解析 backend，不能修改进程级模板。随后只加载最终配置中 `plugins` 明确启用的已安装插件。
插件通过 Python `reme.plugins` entry-point group 暴露其 package。package 内的 `plugin.yaml` 只有两个可选 mapping：
`backends` 将注册名映射到 `module:Class`，`application_defaults` 提供低优先级的 `ApplicationConfig` 配置片段。
entry-point 名称就是插件标识；使用
应用配置的 `plugins` 列表或 CLI 的 `plugins=[...]` override 显式启用插件。插件注册因此只影响当前 Application；两个插件提供相同
`(component_type, backend)` 时会在装配阶段失败，
不会互相覆盖。

配置的 `extends` 可以继承内置配置、已安装的命名配置或文件配置。用 `reme plugins list` 查看本机插件，用 `reme plugins validate <name>` 检查插件能否加载。历史评测插件应在它们声明的 ReMe 版本中安装和验证。

### 4.3 Component.bind

组件之间的依赖用 `BaseComponent.bind()` 声明。启动时 `Application._topological_order()` 读取每个组件的 `dependencies`
，按拓扑顺序启动。

```mermaid
flowchart LR
    A["Component.__init__<br/>self.keyword_index = self.bind(...)"] --> B["Dependency placeholder"]
    B --> C["Application._topological_order()"]
    C --> D["component.start()"]
    D --> E["_resolve_bindings()"]
    E --> F["self.keyword_index = app_context.components[type][name]"]
    F --> G["component._start()"]
```

`BaseComponent.bind(name, BaseClass, optional=True)` 的规则：

| 场景                        | 行为                                          |
|-----------------------------|-----------------------------------------------|
| `name` 为空                 | 返回 `None`，跳过依赖                         |
| `app_context` 存在          | 从 `app_context.components[ctype][name]` 查找 |
| 依赖缺失且 `optional=True`  | 解析为 `None`                                 |
| 依赖缺失且 `optional=False` | 启动时报错                                    |
| standalone 模式             | 可用 `default_factory` 创建自有组件           |

### 4.4 Ref

用到组件的 Step 自己声明 `Ref`，从 `reme.core.dependencies` 导入。每次调用先查 Step 参数，再查本次上下文。如果没有直接传入实例，就用配置的名称从应用取组件，缺省名称是 `default`。缓存只在本次调用中有效。

例如，`WebSearchStep` 声明 `search = Ref(BaseSearch, ComponentEnum.SEARCH)`。在 Step 配置里写 `search: default` 就会选中 `components.search.default`。

## 5. Application 生命周期

`Application` 的职责是把配置转换成运行时对象，并按顺序启动和关闭。

```mermaid
flowchart LR
    A["Application(**kwargs)"] --> B["ApplicationContext(**kwargs)<br/>解析 ApplicationConfig"]
    B --> C["_init_components()"]
    C --> D["_init_jobs()"]
    D --> E["async with app"]
    E --> F["app.run_job() / app.run_stream_job()"]
    F --> G["app.close()"]
```

启动顺序在 `Application._start()` 中：

```mermaid
flowchart LR
    A["创建 thread_pool，可选"] --> B["components 拓扑排序"]
    B --> C["启动 components"]
    C --> D["启动 SequentialJob"]
    D --> E["启动 StreamJob"]
    E --> F["启动 BackgroundJob"]
    F --> G["启动 CronJob"]
```

关闭时按 `_started_components` 的反序关闭，保证依赖方先关闭，被依赖方后关闭。

## 6. Job 模型

Job 是外部可调用能力或后台任务的编排单元。配置位置是 `reme/builtin/config/default.yaml` 的 `jobs:`。

### 6.1 SequentialJob

`BaseJob` 是抽象基类，负责解析 Step 和跟踪执行。配置里的 `backend: base` 对应顺序执行的 `SequentialJob`。

```mermaid
flowchart LR
    Caller["Caller"] --> Job["SequentialJob<br/>job(**kwargs)"]
    Job --> Ctx["RuntimeContext<br/>merged_kwargs"]
    Ctx --> S1["Step 1<br/>await step(context)"]
    S1 --> D1["读写 context.data / response"]
    D1 --> S2["Step 2<br/>await step(context)"]
    S2 --> D2["读写 context.data / response"]
    D2 --> Resp["context.response"]
    Resp --> Caller
```

关键源码行为：

| 源码             | 行为                                                   |
|------------------|--------------------------------------------------------|
| `_start()`       | 把 YAML 中每个 step config 解析成 `(step_cls, params)` |
| `_build_steps()` | 每次调用都创建新的 Step 实例，避免跨请求共享状态       |
| `__call__()`     | 创建 `RuntimeContext`，按顺序执行 step                 |
| 异常处理         | 捕获异常，`response.success=False`，`answer=str(e)`    |

### 6.2 StreamJob

应用、一次性 CLI 和 HTTP 共用 `StreamJob.stream()`。它按 `stream_queue_size` 创建队列，在消费者提前退出时取消并等待生产任务。HTTP 负责 SSE 和心跳。

| 行为      | 说明                                                      |
|-----------|-----------------------------------------------------------|
| context   | 带 `stream_queue`                                         |
| Step 输出 | 调用 `context.add_stream_string(text, ChunkEnum.CONTENT)` |
| 异常      | 写入 `ChunkEnum.ERROR`                                    |
| 结束      | 总是发送 `DONE` chunk                                     |

### 6.3 BackgroundJob

`BackgroundJob` 用于长运行循环，例如文件监听。它在构造时强制 `enable_serve=False`。

```mermaid
flowchart LR
    A["Application 启动 BackgroundJob"] --> B["_start() 创建 stop_event 和 task"]
    B --> C["_run_with_supervisor()"]
    C --> D["await self()"]
    D --> E{"异常?"}
    E -->|否，正常返回| F["结束"]
    E -->|是且 supervisor = True| G["指数退避 + jitter"]
    G --> C
    E -->|是且 supervisor = False| H["抛出异常"]
    I["close()"] --> J["stop_event.set()"]
    J --> K["等待 close_timeout，超时 cancel"]
```

默认情况下，后台 Job 顺序执行配置的 `steps`，执行完就退出。需要自定义循环时，子类可以覆盖
`async def _run(self, context)`，定期检查 `context.stop_event.is_set()`，并在正常退出时返回
`context.response`。异常应向上抛出，让 supervisor 决定是否重启。每次重启都会创建新的上下文，开启追踪后还会单独记录这次执行。

### 6.4 CronJob

`CronJob` 和 `BackgroundJob` 共享后台任务的重试与停止逻辑。Cron 使用 `cron` 表达式调度。

```yaml
jobs:
  nightly_version:
    backend: cron
    cron: "0 3 * * *"
    steps:
      - backend: version_step
```

使用 `croniter` 按 `app_config.timezone` 计算下一次触发时间。[初始化和定时阶段](./configuration.md#cron-初始化)各有一组步骤，手动调用默认选择定时阶段。启动失败由 supervisor 重试，定时执行失败后等待下一次触发。

### 6.5 默认 Job 类型分布

默认配置的 `version` 和 `search` 使用 `base`，各返回一个响应。`studio` 的 `chat` 使用 `stream` 返回流。后台 Job 仅内部运行，定时 Job 默认不对外开放。

## 7. Step 模型

Step 继承 `BaseStep` 并实现 `execute()`。例如 `fs_shell_step` 和 `fs_python_step` 校验输入、收紧本次文件访问范围，再通过 FileSystem 执行命令或脚本。

```mermaid
flowchart LR
    A["Job._build_steps()"] --> B["Step.__init__()"]
    B --> C["加载 prompt<br/>类名对应 YAML + prompt_dict override"]
    C --> D["Step.__call__(context, **kwargs)"]
    D --> E["清理 Ref cache"]
    E --> F["RuntimeContext.from_context()"]
    F --> G["input_mapping"]
    G --> H["execute()"]
    H --> I["output_mapping"]
    I --> J["返回 result"]
```

### 7.1 RuntimeContext

`RuntimeContext` 是一次 Job 调用内所有 Step 共享的上下文：

| 字段           | 说明                                             |
|----------------|--------------------------------------------------|
| `response`     | 最终返回的 `Response(answer, success, metadata)` |
| `data`         | 自由字典，保存输入参数和中间结果                 |
| `stream_queue` | 流式 Job 的输出队列                              |
| `stop_event`   | 后台 Job 的停止信号                              |

Step 里常见写法：

```python
assert self.context is not None
query = self.context.get("query", "")
self.context["processed_query"] = query.strip().lower()
self.context.response.answer = "..."
self.context.response.metadata["key"] = "value"
return self.context.response
```

### 7.2 input_mapping / output_mapping

`BaseStep.__call__()` 会在执行前后调用 `RuntimeContext.apply_mapping()`：

```yaml
steps:
  - backend: some_step
    input_mapping:
      user_query: query
    output_mapping:
      result: final_result
```

语义是把 `context.data[source]` 复制到 `context.data[target]`。

### 7.3 dispatch_steps

在 Step 的 `execute()` 中，`await self.dispatch_steps(["version_step"])` 按注册名创建子 Step。也可以传带 `backend` 的配置字典。子 Step 共用本次调用的上下文和响应。

## 8. 内置配置里的组件

`default` 提供存储、文件系统和三个索引组件。`studio` 继承这些组件，并增加定位、模型、Agent、联网搜索和语音组件。

| 组件 | 实例 | Backend |
| --- | --- | --- |
| `storage` | `local` | `local` |
| `file_system` | `default` | `base` |
| `keyword_index` | `default` | `bm25` |
| `tag_index`, `file_graph`, `location` | `default` | `local` |
| `as_llm` | `default` | `${LLM_BACKEND:-openai}` |
| `agent_wrapper` | `default` | `agentscope` |
| `search`, `asr`, `tts` | `default` | `dashscope` |

三个 agent 后端统一通过 `reply_stream()` 执行，`reply()` 收集同一条流，返回
[`AgentReply`](../../reme/schema/agent_reply.py) 字典：`session_id`、最终文本 `result`、`structured_output`、
本次调用的 `usage`、`status`、`error`、`raw` 和完整、有序的 JSON `events`。两种模式均支持 `output_schema`。
只有 `completed` 表示成功；`failed`、`interrupted` 和 `waiting` 保留未完成的结果。启动、传输异常和调用方的
取消继续传播。两种模式均按调用记录一次已报告的 token 用量；无法获取用量时为 null。

[`StreamChunk`](../../reme/schema/stream_chunk.py) 使用 `start`、追加内容的 `delta` 和 `end` 操作。
start/end 的非 null 内容替换对应块的累计内容；null 表示不变，action=skip表示清空。会话、调用、消息、内容块和
工具调用 ID 用于关联更新。`metadata.native` 保留完整原生事件，包括未知字段和诊断通知。
`reply_end.chunk` 携带上述结果字段，不含 `events`；`reply_start`/`reply_end` 包含一次 agent 调用内的模型与工具
循环，DONE 仅关闭传输。`collect_reply(stream)` 与 `replay_reply(reply)` 在异步流和 JSON 结果间无损转换，保留
payload、顺序、原生元数据和终止状态；缺少或重复的终止结果会明确报错。

`raw` 保留原生结果：AgentScope 的最终消息在 `raw.message`，额外结构化结果在 `raw.structured_response`；
Claude 保留 `ResultMessage`，Codex 保留 `TurnResult`。需要原样重放时应保存完整 AgentReply；原生会话历史提供
item 快照，不含原始流的逐次增量。Studio 合并内容快照，展示结构化输出和终止状态，历史刷新保留已有实时事件。
HTTP `stream_chunks()` 完整返回错误事件和 DONE，CLI 与文本辅助函数单独处理报错。
纯文本生产者使用默认 `delta` 操作。

AgentScope wrapper 支持上述会话操作，保留现有 Agent 生成流程。`resume` 恢复模型上下文；显式 `session_id`
在该 ID 下使用新的模型上下文，同时保留显示历史。`{mem_session_dir}/agentscope/<UUID>.jsonl` 原子保存当前
SDK 状态及 `agentscope/history/<UUID>.jsonl` 中已提交的字节位置。显示日志只追加新增或修改的消息尾部，
已完成的内容块快照替代流式增量；序列化和解析在线程中执行。备份时需一起保留两个文件。
读取忽略未提交的日志尾部，下一次写入仅清理该尾部。压缩不会丢失显示历史。
回复、压缩和 idle 追加共用会话锁；读取和 fork 不等待生成。immediate 追加进入队列，在安全的模型输入或回复边界
处理，落盘后才返回。追加保留展示策略，并通过 `message_id` 在重启后保持幂等。等待审批或外部执行也视为活跃状态。会话所有权和运行状态限定在
同一个 Application 中，独立进程不能并发写入同一会话。

Codex wrapper 通过 `app_server: default` 或 `app_server: oauth` 引用共享组件。多个 wrapper 可以共享同一个进程，
并分别配置模型、指令和会话。不传 `session_id` 时创建新 thread；传回已有 `session_id` 时续聊。
不同 thread 可以并发，同一 thread 的操作串行。

传入 `fork_session=True` 和 `resume` 或 `session_id`，可继承来源会话的原生上下文。
模型、指令、turn 设置和 job 工具由当前 wrapper 配置与调用参数提供；重启后重新从应用配置和 Step 构造。
来源为空且尚无原生 rollout 时，创建使用当前配置的独立 thread。
原生会话准备被拒绝或取消时，保留之前有效的运行中设置和工具绑定。

`create_session()` 在首次查询前保留 `effort` 等进程内 turn 设置。
`output_schema` 只作用于本次调用；省略时使用调用方 wrapper 的默认值，显式传 `None` 在本次调用关闭该默认值。

临时只读分身从提示词接收选中的收件箱条目，按需阅读源记录并通过 `submit_chat_reply` 提交决定。只有明确提交的文本追加到前台会话，
分身推理过程与普通回复留在分身中。Codex 把追加内容保存在原生 rollout，不保存另一份应用消息副本。
`reme_agents/` 保存任务配置、收件箱、发件箱、个人记忆和会话引用。每日记录保存提醒正文，Remy 的 Inbox 保存通知引用和处理收据，
Outbox 保存交付事实。对话内容保存在原生会话历史中。

各 Runtime 管理自己的执行状态、活动状态与实时输出，对话接口据此生成 Remy 和各具名 Runtime 的视图。桌面通过 `watch_agent_session` 订阅。Codex 原生状态通知只负责操作完成与断连处理。
三个 wrapper 都支持 `append_session(..., role="user" | "assistant")`，只追加上下文，不触发模型生成，默认角色为 `assistant`。
同一 `message_id` 重试时必须保持内容和角色一致。注入消息的 `source="proactive"` 与角色独立，重载或 fork 后仍保留。
`SessionSnapshot.revision` 是与活动状态无关、重载后稳定的内容指纹。通过 `expected_revision` 追加时，
即使没有新的模型轮次，追加 user 消息等内容变化也会使旧决策失败；`expected_turn_id` 仅检查模型轮次锚点。
两种检查都在会话写锁内执行；已提交且内容一致的 `message_id` 可携带旧版本安全重试。
提醒分身提交文本时传递来源版本，过期决策保留收件箱消息，等待重新评估。
`append_session(..., delivery="idle" | "immediate")` 在消息中保留投递方式与来源会话。`idle` 等待生成结束，
`immediate` 可以在原生轮次执行期间提交。Codex 读取会话、查询状态时，可恢复的 SDK 异常统一为
`ConnectionError`；校验错误与取消继续传播。

Claude Code 使用原生流式输入和零推理回执保存追加消息。
`{mem_session_dir}/claude_sessions/<UUID>.json` 保留原生存储位置、来源及跨重启的重试标识，继续支持显式配置
工作区外的 `mem_session_dir`。历史和状态读取不等待生成；追加、压缩与生成共用会话锁。
空会话包含一条隐藏的原生种子输入。
`continue_conversation=True` 先定位当前项目最近的主会话，再获取它的会话锁；外部 `session_store` 同样支持，
没有历史会话时创建新会话。
恢复和 fork 会使用已保存的原生 `cwd`；显式传入不同目录会报错。查询启动被拒绝时，保留先前的轮次锚点与
审批状态，只有原生历史确认接受输入后才更新。

`session_read` 和 `session_status` Job 使用各自 Step 配置中指定的 wrapper。
先通过 `reme start config=studio` 启动服务，再在另一个终端调用：

```bash
reme session_read session_id=YOUR_SESSION_ID
reme session_status session_id=YOUR_SESSION_ID
```

`await wrapper.get_session_path(session_id)` 返回原生会话文件的 `Path`；Codex 未提供路径时返回 `None`。
第一轮对话前文件可能尚未创建。查询错误继续传播，返回路径必须位于配置的 `codex_home` 内。
AgentScope 和 Claude Code 也返回各自的原生会话文件；Claude 配置外部 `session_store` 时返回 `None`。
路径查询不恢复会话，也不生成新的回复。

`await wrapper.session_exists(session_id)` 检查会话是否可恢复，包括尚未生成 rollout 的 Codex 活跃空会话；
不支持该能力的后端抛出 `NotImplementedError`。

默认使用 `approval_mode: deny_all` 和 `sandbox: full-access`；SDK 将该模式映射为 `approval_policy: never`，
可用工具直接执行，不经过人工或模型审批。需要新增权限的请求直接拒绝，不弹出审批。
如需自动审批，可显式设置 `approval_mode: auto_review`。工具白名单与注入参数约束继续生效。

使用 API key 和自定义 `base_url` 时，共享组件会配置独立的 Responses provider，默认直接使用 HTTP/SSE。
仅当端点支持 Responses WebSocket 传输时，才在 `codex_app_server` 上设置 `supports_websockets: true`。
显式 `config_overrides` 优先于自动生成的 provider 默认值。

API key 模式默认使用 `qwen3.8-max` 处理主对话、代码审查、子任务和原生记忆整合，使用 `qwen3.8-flash`
处理自动审批和原生记忆提取。模型目录、主请求和默认子任务的 reasoning 均设为 `xhigh`。
模型目录仅开放 `xhigh` 档位，使原生自动审批也使用该档位，避免继续采用 SDK 内部的 `low` 默认值。
主模型由 wrapper 的 `model` 配置，其余原生配置显式写在
`codex_app_server.default.config_overrides` 和 `model_catalog` 中；ReMe 将原生 Codex 模型目录写为共享组件私有目录内的
可重建元数据。`auto_review_model_override` 单独选择审批模型，仅修改主模型不会改变审批模型。原生会话压缩沿用
thread 的模型。OAuth 使用账号支持的模型，通过独立的 `CODEX_OAUTH_MODEL_NAME` 覆盖。
默认模型使用的环境变量见 [studio.yaml](../../reme/builtin/config/studio.yaml)。

在 `components.codex_app_server.<名称>`（`backend: sdk`）中配置 `auth_mode`、`api_key`、`base_url`、`codex_home`、
`codex_bin`、`config_overrides` 和 `experimental_api`。默认 Codex 目录为 `{workspace_dir}/.codex`。
多个服务组件需要独立账号或会话存储时，分别显式配置 `codex_home`。

Codex 通过 `dynamicTools` 绑定本次会话的 Job。AgentScope 使用函数工具，Claude Code 使用 SDK 内置 MCP 服务。
三个后端每轮都按当前配置和原始 Job 名检查工具权限，续聊和分叉也一样。断线后不会自动重放工具调用。
文件传输由 [Agent 所在机器](./services.md#file-transfers)处理本机路径。

## 9. 新增 Step

### 9.1 最小 Step

假设要新增一个把输入文本转大写的 Step。

新建文件，例如 `reme/steps/system/uppercase.py`：

```python
from ..base_step import BaseStep
from ...core.registry import R


@R.register("uppercase_step")
class UppercaseStep(BaseStep):
    async def execute(self):
        assert self.context is not None
        text = self.context.get("text", "")
        result = str(text).upper()

        self.context["uppercase_text"] = result
        self.context.response.answer = result
        self.context.response.metadata["length"] = len(result)
        return self.context.response
```

### 9.2 让 Step 被注册

确认 `reme/steps/system/__init__.py` import 了新模块。新增：

```python
from . import uppercase
```

原因：`@R.register("uppercase_step")` 只有在模块被 import 后才会执行。

### 9.3 访问组件

可以参考 [WebSearchStep](../../reme/steps/search/web_search.py)。下面的示例只返回搜索正文。

```python
from ...components.search import BaseSearch
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("search_text_step")
class SearchTextStep(BaseStep):
    search = Ref(BaseSearch, ComponentEnum.SEARCH)

    async def execute(self):
        result = await self.search.search(self.context["query"])
        self.context.response.answer = result.content
        return self.context.response
```

Job 的参数校验与 Step 都可以通过 `self.context.arguments` 取得业务参数。工具注入的 `tool_context_id` 和以下划线开头的内部字段仍保留在 `self.context.data`。

### 9.4 Step 设计建议

| 建议                                                | 原因                                             |
|-----------------------------------------------------|--------------------------------------------------|
| 从 `context` 读取输入，向 `context` 写中间结果      | 多 Step Job 依赖同一个上下文传递数据             |
| 最终结果写到 `context.response`                     | Service 和 client 只关心标准 `Response`          |
| 不在 Step 实例上保存请求级状态                      | 每次 Job 调用会重建 Step，但保持无状态更容易测试 |
| 需要中断的后台循环检查 `context.stop_event`         | `BackgroundJob.close()` 依赖 stop_event 优雅退出 |
| 流式输出只在 StreamJob 中调用 `add_stream_string()` | 普通 Job 没有 stream queue                       |

### 9.5 单测示例

可以直接实例化 Step 并传入 `RuntimeContext`：

```python
import pytest

from reme.core.context import RuntimeContext
from reme.steps.system.uppercase import UppercaseStep


@pytest.mark.asyncio
async def test_uppercase_step():
    ctx = RuntimeContext(text="hello")
    resp = await UppercaseStep()(ctx)
    assert resp.answer == "HELLO"
    assert ctx["uppercase_text"] == "HELLO"
```

## 10. 新增 Job

Job 通常不需要写 Python 类，只需要在配置里编排已有 Step。只有需要新的运行方式时，才新增 Job backend。

### 10.1 新增普通请求型 Job

将配置保存为例如 `/path/to/uppercase.yaml`，继承默认服务并添加 Job：

```yaml
extends: default

jobs:
  uppercase:
    backend: base
    description: "Convert text to uppercase."
    parameters:
      type: object
      properties:
        text:
          type: string
          description: "input text"
      required:
        - text
    steps:
      - backend: uppercase_step
```

在一个终端启动这份配置并保持运行：

```bash
reme start config=/path/to/uppercase.yaml
```

在另一个终端调用 Job：

```bash
reme uppercase text="hello"
```

调用链：

```mermaid
flowchart LR
    CLI["CLI<br/>reme uppercase text=hello"] --> HTTP["HTTP Client"]
    HTTP --> Req["POST /uppercase"]
    Req --> S["HttpService"]
    S --> J["uppercase SequentialJob<br/>job(text='hello')"]
    J --> Step["uppercase_step<br/>await step(context)"]
    Step --> Resp["context.response.answer = HELLO"]
    Resp --> JSON["Response JSON"]
    JSON --> CLIOut["CLI print answer"]
```

### 10.2 新增多 Step Job

一个 Job 可以串联多个 Step：

```yaml
jobs:
  demo_echo:
    backend: base
    description: "Normalize query, then echo it."
    parameters:
      type: object
      properties:
        query:
          type: string
          default: ""
        min_score:
          type: number
          default: 0.5
    steps:
      - backend: demo_echo_step1
      - backend: demo_echo_step2
```

第一个 Step 写入：

```text
context["processed_query"]
context["adjusted_min_score"]
```

第二个 Step 再读取这些字段并写最终 `response`。

### 10.3 新增 Stream Job

配置使用 `backend: stream`：

```yaml
jobs:
  stream_uppercase:
    backend: stream
    description: "Stream uppercase text."
    parameters:
      type: object
      properties:
        text:
          type: string
      required:
        - text
    steps:
      - backend: uppercase_prepare_step
      - backend: uppercase_stream_step
```

流式 Step 示例：

```python
from ..base_step import BaseStep
from ...core.registry import R
from ...enumeration import ChunkEnum


@R.register("uppercase_stream_step")
class UppercaseStreamStep(BaseStep):
    async def execute(self):
        assert self.context is not None
        for ch in self.context.get("uppercase_text", ""):
            await self.context.add_stream_string(ch, ChunkEnum.CONTENT)
        return self.context.response
```

### 10.4 新增后台 Job

假设已经注册了一个监听事件并响应停止信号的 `my_watch_step`。

配置使用 `backend: background`：

```yaml
jobs:
  my_watch_loop:
    backend: background
    steps:
      - backend: my_watch_step
```

后台 Job 的特点：

| 特点          | 说明                                                 |
|---------------|------------------------------------------------------|
| 不对外暴露    | `BackgroundJob.__init__()` 强制 `enable_serve=False` |
| 有 supervisor | 默认异常后指数退避重启                               |
| 有 stop_event | close 时通知循环退出                                 |
| 适合监听/消费 | 文件监听、队列消费、周期性长循环                     |

### 10.5 新增 Cron Job

配置使用 `backend: cron`：

```yaml
jobs:
  daily_version:
    backend: cron
    cron: "30 3 * * *"
    steps:
      - backend: version_step
```

`cron` 表达式无效时会在启动时报错。

### 10.6 什么时候需要新增 Job backend

大多数场景只需要新增 Step + YAML Job。只有这些情况才考虑新增 `reme/jobs/*.py`：

| 需求                       | 是否需要新 Job 类            |
|----------------------------|------------------------------|
| 新增一个业务命令           | 否，用 `backend: base`       |
| 串联多个已有步骤           | 否，用 `steps:`              |
| 要 SSE/流式输出            | 否，用 `backend: stream`     |
| 要后台循环                 | 否，用 `backend: background` |
| 要 cron 定时               | 否，用 `backend: cron`       |
| 要全新的调度/并发/事务语义 | 是，新增 Job backend         |

新增 Job backend 的最小形态：

```python
from .sequential import SequentialJob
from ..core.registry import R


@R.register("my_job_backend")
class MyJob(SequentialJob):
    async def __call__(self, **kwargs):
        # 自定义调度逻辑
        return await super().__call__(**kwargs)
```

同样需要确保模块被 `reme/jobs/__init__.py` import。
