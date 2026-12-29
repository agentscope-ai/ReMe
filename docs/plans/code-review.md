# ReMe 0.5 代码评审

基于主仓库 `13d3d702`。以下五项均已确认并完成。本次只更新源码，不发布任何包。

| 编号 | 处理结果 | 影响范围 |
| --- | --- | --- |
| [01](#review-01) | 已删除无人调用的 HTTP 响应校验函数 | ReMe CLI |
| [02](#review-02) | 已将引擎源码版本改为 0.1.5，暂不发布 | 引擎构建和主包依赖 |
| [03](#review-03) | 已修复重启回执误确认 | HTTP、SSE、MCP |
| [04](#review-04) | 已统一拒绝空白标签 | 搜索请求和公开 schema |
| [05](#review-05) | 已改为显式传递 Step 上下文 | 工作区权限、取消和结果记录 |

## 发布版本与依赖

| 包 | 评审时 PyPI 最新版 | 本次源码版本 |
| --- | --- | --- |
| [reme-ai](https://pypi.org/project/reme-ai/0.5.0/) | 0.5.0 | 0.5.1 |
| [reme-app](https://pypi.org/project/reme-app/0.1.0/) | 0.1.0 | 0.1.1 |
| [reme-engine](https://pypi.org/project/reme-engine/0.1.4/) | 0.1.4 | 0.1.5 |

主包继续依赖已发布的 `reme-app==0.1.0` 和 `reme-engine==0.1.4`。独立插件 `reme-auto-finance` 仍为 0.1.0。升级主包依赖前，应先确认相应的新版本可以安装。升级框架时，主包的基础依赖、代理扩展、插件和中英文示例需要同时更新。

<a id="review-01"></a>
## 01 删除未使用的响应校验函数

[原来的 `decode_job_response`](https://github.com/agentscope-ai/ReMe/blob/13d3d702ae30753c192902b23dab62116d2d42cd/reme/core/services/output.py#L6-L16) 在仓库中只剩定义，也没有从包入口导出。检查相关下游的工作区和远程默认分支后，未发现调用方。
[远程 CLI](../../app/src/services/cli.py#L154) 的普通请求和流式请求已经由[框架 HTTP 客户端](../../app/src/components/service_client/http.py#L16)校验。
两套规则对下面的输入给出相反的结果。

| 输入 | `decode_job_response` | 框架客户端 |
| --- | --- | --- |
| `{"success":false,"answer":null,"metadata":{}}` | 接受 | 拒绝，缺错误码 |
| `{"success":true,"answer":1}` | 拒绝，缺元数据 | 接受 |

**已完成**  只删除旧函数，保留[输出渲染](../../reme/core/services/output.py)和仍在使用的 `json` 导入。协议测试集中在[客户端测试](../../app/tests/unit/test_clients.py)，覆盖普通响应和流结束事件。

<a id="review-02"></a>
## 02 区分已发布引擎和下一版源码

[主包](../../pyproject.toml#L32) 固定依赖 `reme-engine==0.1.4`。评审时引擎源码也标为 `0.1.4`，但[已发布标签](https://github.com/agentscope-ai/ReMe/tree/engine-v0.1.4/rust)之后的文档键校验和类型声明已经变化。

在 macOS ARM64 和 Python 3.12 上，分别安装两个 wheel，运行同一套 `engine/tests/python`。未改动的主分支使用已发布的 wheel 时也出现了同样的 4 个失败。

| 检查 | 已发布的 0.1.4 | 本地构建的 0.1.5 |
| --- | --- | --- |
| 插入 4,097 字节的键后，按该键限制搜索 | 插入成功，查询报长度超限 | 查询命中 |
| `export_documents` 收到空键或含 NUL 的键 | 两种输入都被接受 | 两种输入都被拒绝 |
| 安装后的类型声明和公开导出 | 声明多出 `RemeConfiguration`、`RemeEvent` 和 `RemeStopScope` | 一致 |
| [绑定测试](../../engine/tests/python/) | 42 通过，4 失败 | 46 通过 |

**已完成**  将[引擎源码版本](../../engine/Cargo.toml#L4)和锁文件更新到 `0.1.5`，保留边界测试。主包继续依赖已发布的 `0.1.4`。本次不打标签、不发布。后续按[引擎发布流程](../../engine/README.md#development-and-release)单独发布，等目标平台的 wheel 可安装后再评估主包升级。

<a id="review-03"></a>
## 03 重启确认应检查成功回执里的完整 ID

[原来的重启确认逻辑](https://github.com/agentscope-ai/ReMe/blob/13d3d702ae30753c192902b23dab62116d2d42cd/app/src/services/restart.py#L41-L45)在发送完最后一段响应后，只检查响应字节中是否包含预留的 ID。
[MCP 工具](../../app/src/services/mcp.py#L53) 在渲染最终结果前就登记了预留请求。HTTP 200 也可以承载 JSON-RPC 错误。

在独立的 ASGI 测试中，先预留 `ticket-r1`，再发送 HTTP 200。以下两个响应都调用了 `confirm_restart("ticket-r1")`。

- `{"error":{"message":"request ticket-r1 was not delivered"}}`
- `{"result":{"answer":{"restart_id":"ticket-r1-else"}}}`

通过 FastMCP 的 `/mcp` 路由和自定义 `mcp_result` 也能复现。让工具返回带有 `isError: true` 的 `Failed ticket-r1`，或成功文本 `Reserved ticket-r1-other`，两者都触发了确认。验证时使用应用的真实 HTTP 服务和模拟的守护进程，未重启实际服务。

**已完成**  [HTTP 和 SSE](../../app/src/services/restart.py#L20) 要求请求成功、状态为 `reserved`、ID 完整匹配，流式响应只接受 `done` 事件。[MCP](../../app/src/services/mcp.py#L37) 先校验 JSON-RPC 成功响应和工具状态。结构化结果优先，纯文本回执中的 ID 必须是独立的词。[交接逻辑](../../app/src/services/restart.py#L38)在最后一段发送完毕后才通知守护进程。

[HTTP 测试](../../app/tests/unit/test_http.py#L206)覆盖分段发送、断开连接、截断、过期状态和非最终事件。[MCP 测试](../../app/tests/unit/test_mcp.py#L110)通过真实路由验证默认回执、自定义文本、错误结果、相似 ID 以及结构化内容与文本冲突。在隔离环境安装本次构建的框架 wheel，使用[真实守护进程](../../tests/integration/test_managed_restart.py)验证了重启和回执顺序。

<a id="review-04"></a>
## 04 搜索的输入校验和执行应使用同一组标签

[原来的搜索请求](https://github.com/agentscope-ai/ReMe/blob/13d3d702ae30753c192902b23dab62116d2d42cd/reme/plugins/file_system/steps/search.py#L16-L100) 只在公开 schema 中检查标签数组的长度。校验器检查是否存在非空标签，执行阶段再次去空格和去重，仍保留空字符串。

在独立文件工作区创建一篇正文为 `quasar`、带有 `memory_tags: [mail]` 的笔记，用真实 `search` Job 复现了以下旧行为。

| 输入 | 结果 |
| --- | --- |
| `{"tags":[" "]}` | schema 接受，Job 返回 `invalid_request` |
| `{"query":"quasar"}` | 命中笔记 |
| `{"query":"quasar","tags":[" "]}` | 成功返回空结果 |
| `{"tags":["mail"," "],"tag_match":"all"}` | 成功返回空结果，改为 `any` 则命中 |

**已完成**  [搜索请求](../../reme/plugins/file_system/steps/search.py#L16)逐项检查标签、去掉两端空白，按首次出现的顺序去重。[公开 schema 和真实 Job](../../tests/unit/test_file_system.py#L935) 都拒绝含有空白项的数组。存在关键词时仍可省略标签或传入 `[]`。中英文指南已同步更新[标签匹配规则](../zh/indexes/tags.md)。

<a id="review-05"></a>
## 05 简化 Step 对请求上下文的使用

[框架执行器](../../app/src/jobs/job.py#L202)每次创建新的 Step，绑定设置和组件后调用 `execute(ctx)`。[原来的基类](https://github.com/agentscope-ai/ReMe/blob/13d3d702ae30753c192902b23dab62116d2d42cd/reme/core/application/step.py#L16-L30)要求子类先设置 `self.ctx` 才能读取权限。漏掉这一步会在运行时出错。评审时没有发现不同请求共享同一个 Step。

**已完成**  保留 `execute(ctx)`，删除 13 处 `self.ctx = ctx` 和无人使用的 `BaseStep.prompt`。[权限计算](../../reme/core/application/step.py#L16)、[文件操作](../../reme/plugins/file_system/steps/base.py#L40)和[索引查询](../../reme/plugins/file_system/steps/search.py#L107)显式使用当前请求的上下文。服务、Job 和工具的权限仍然取交集。

[并行调用测试](../../tests/unit/test_file_system.py#L1102)分别验证 `shell` 和 `search`。两个请求只能访问各自的文件。按执行 ID 取消第一个请求后，只有它的取消信号被设置，第二个请求仍能读到授权的文件。

## 本轮保留的行为

- [守护进程](../../app/src/daemon/supervisor.py#L69)按组保存最后一次成功启动的输入。`env` 和 `cli_args` 分别处理，省略沿用，传入即替换，空对象清空，显式 `{"keep":true}` 才保留对应字段。用 `get_launch` 查看脱敏记录。
- [会话回放](../../reme/plugins/context/components/connector/harness/jsonl_replay.py#L139)的进度字段和[转录校验](../../reme/plugins/context/components/resource_store/harness/transcript.py#L152)的令牌分别服务于当前版本的重放、恢复和清理。删除前需要证明当前写入路径已经不再产生相应状态。
- 文件系统权限检查、存储后端的原子写入、同版本重启恢复和第三方协议解析均保留。测试直接使用当前配置结构，避免通过测试工厂隐式修正输入。
