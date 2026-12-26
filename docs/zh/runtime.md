# 服务与权限

给同事开放项目笔记时，先确定谁能连接、能调用哪些命令，以及每条命令能读写哪些目录。下面用一个只读服务演示如何分别设置和验证这三项。

![一次 Shell 请求从客户端到文件系统](../figure/reme5/request.svg)

## 谁能连接服务？ {#token}

只在自己电脑上用，保留默认的 `127.0.0.1:2333`。换端口时，服务端用 `service.port=2444`，客户端用 `port=2444`。容器里的 `127.0.0.1` 指容器自己。

需要令牌时，先在启动服务的环境里设置 `REME_API_TOKEN`，再启动服务。每个客户端都要提供相同的值。这个令牌验证的是服务访问权，持有同一个令牌的人不会因此分到不同的文件权限。

| 从哪里调用 | 令牌放在哪里 |
| --- | --- |
| CLI 或本地 MCP 桥接 | 启动客户端进程的环境变量 `REME_API_TOKEN` |
| HTTP 或网络 MCP | 请求头 `X-ReMe-API-Token`，见 [curl 示例](./http_api.md) |

[服务](../../reme/services/base.py)在启动时读取令牌。保留 Python Job 并监听非本机地址时，[启动检查](../../reme/services/access.py)要求配置令牌。跨机器传输时使用可信网络和加密连接，别把令牌写进 URL 或提交到仓库。

<a id="只发布需要的命令"></a>

## 只读项目笔记，禁用 Python {#reader}

把下面的配置保存为 `reader.yaml`。它只开放健康检查、帮助和 Shell。Shell 只能读项目目录，不能写文件，也不能运行 Python。

```yaml
extends: file_system
service:
  port: 2444
  jobs: [health_check, help, shell]
components:
  file_system:
    default:
      read_only: true
jobs:
  refresh_indexes:
    enabled: false
  reconcile_indexes:
    enabled: false
  python:
    enabled: false
  shell:
    steps:
      - backend: fs_shell_step
        read_paths: [project_dir]
        write_paths: []
```

这里有两个容易混淆的设置。`service.jobs` 决定客户端能直接调用哪些 Job。**只隐藏 `python` 仍然能在 Shell 里运行 Python。** 在这个预设里，`jobs.python.enabled: false` 会同时关闭独立的 Python Job 和 [Shell 里的 `python`、`python3`](../../reme/steps/file_system/execution.py)。

这里的 Shell 命令直接读取文件。从 `file_system` 继承的两个索引任务即使没有列在 `service.jobs` 中，也会在后台运行。示例关闭了这两个任务，避免它们反复尝试把索引快照写入只读工作区。

[文件步骤](../../reme/steps/file_system/_base.py)把 `project_dir` 解析为整个项目根目录，包括里面的**所有项目**。如果只想共享一个项目，请用只包含获准资料的独立工作区。以后开放 `search` 等其他 Job 时，也要分别检查它们能读哪些路径。

在终端一准备两个空目录。[只读模式](../../reme/components/file_system/service.py)不会代你创建它们。确认 2444 端口空闲后启动。

```bash
mkdir -p .reme-demo-reader/project .reme-demo-reader/session
reme start config=reader.yaml workspace_dir=.reme-demo-reader
```

<a id="只让-shell-读项目目录"></a>

## 验证权限 {#verify}

在终端二运行。帮助里应只有 `health_check`、`help` 和 `shell`，第二条可以列出项目。空目录没有输出也正常。

```bash
reme help port=2444
reme shell port=2444 cmd="ls remefs://project"
```

分别运行下面三条命令，**三条都应失败**。它们检查会话读取、项目写入和 Python 执行权限。请用不存在的 `check.md` 验证写入因权限被拒绝，确认没有创建文件。即使连错服务，`set -C` 也会保护已有文件。

```bash
reme shell port=2444 cmd="ls remefs://session"
reme shell port=2444 cmd="set -C && echo test > remefs://project/check.md"
reme shell port=2444 cmd="python -c 'print(42)'"
```

看退出码和报错判断结果。若出现 `42` 或成功写入，先核对端口、启动时加载的 YAML 和 `jobs` 的缩进。改完配置后重启服务再验证。

## 为什么帮助里有命令，助手却用不了？

按下面的顺序检查[服务范围](../../reme/core/job_scope.py)。把命令写进帮助或 Skill，不会让助手多出权限。

| 检查项 | 对调用的影响 |
| --- | --- |
| 预设与 `enabled` | `file_system` 提供 `list_context`，`default` 额外加载 `manage_agent`。`enabled` 默认为 `true`，设为 `false` 后停止执行和发布 |
| `expose` | `false` 仅供内部调用，`true` 允许通过 HTTP、MCP 和 CLI 调用。普通和流式 Job 默认开放，定时 Job 默认内部使用，后台 Job 始终内部使用。MCP 和 Agent 跳过流式 Job |
| [`commands`](./configuration.md#commands) | 文件系统为 Shell 和 Python 设置同一份命令白名单。各自的 Step 和当前任务只能进一步收窄范围 |
| `service.jobs` | 只选择已启用且可发布的原始 Job 名。空列表不发布 Job。嵌套调用只能进一步收窄范围 |
| `service.injected_job_kwargs` | MCP 按固定值计算工具参数。例如给 `list_context` 固定 `type: project` 后，调用方只需传 `project_name`。HTTP 和 MCP 都拒绝覆盖固定值。 |
| 传输方式 | 网络 MCP 不直接操作客户端的本机路径。上传和下载见[本机传输目录](./integration.md#file-transfers) |
| 批次和路径 | [Context Agent](./context_agent.md) 的 `read_inbox` 属于当前批次。读完清单里所有必需材料后，Shell 和 Python 才能在授权的目标目录内写入。更改工具描述不会扩大授权 |

通过 `reme start job=version` 发起的本地调用也要检查 `expose`。例如，设置 `jobs.version.expose=false` 后，`reme start job=version` 会被拒绝，应用内部仍能用 `app.run_job("version")`。`service.jobs` 只限制服务发布的 Job。

## 嵌入应用时谁负责资源

如果只用命令行，启动和关闭应用都由服务负责。自己写 Python 程序嵌入 ReMe 时，用 `async with Application(**config)` 管理启动和关闭。要在程序里提供服务，用 `create_service(app)` 选择服务。组件用 `bind()` 声明自己需要什么，步骤用 `Ref` 找到组件。比如先打开存储，再启动文件系统，关闭时顺序相反。

停机期间用 `replace_component()` 换掉的组件，下次启动时也会绑定到使用它的组件。启动失败时，回滚会等文件引擎的工作线程退出。ReMe 负责关闭自己创建的模型客户端，调用方负责关闭自己传入的模型或 HTTP 客户端。

合法的定时计划没有后续日期时，Job 会等待 `wake_on` 事件或停机。事件只触发常规步骤，不重复执行 `init_steps`。

只有受监督的 worker 加载 [`restart_service`](./http_api.md#restart)。它默认对外开放。若配置了 `service.jobs`，需要把 `restart_service` 列入其中才能远程重启。设置 `jobs.restart_service.expose=false` 可关闭所有外部入口。要长期运行服务，见[部署服务](./deployment.md)。命令参数见 [Job API](./reference/jobs.md)。

如果候选进程启动失败，监督进程会用上一次健康运行时保存在内存里的配置尝试恢复一次。即使 YAML 已经改过，恢复时也不会因此切到其他工作区。恢复后请重新核对运行编号。
