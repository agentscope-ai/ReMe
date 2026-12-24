# 服务与权限

假设你要给同事一个只读服务。他可以查项目笔记，但不能改文件，也不需要运行 Python。分三步检查。**谁能连进来？连上后能用哪些命令？命令能碰哪些文件？**

![一次 Shell 请求从客户端到文件系统](../figure/reme5/request.svg)

## 谁能连接服务？ {#token}

只在自己电脑上用，保留默认的 `127.0.0.1:2333`。换端口时，服务端用 `service.port=2444`，客户端用 `port=2444`。容器里的 `127.0.0.1` 指容器自己。

需要令牌时，先在启动服务的环境里设置 `REME_API_TOKEN`，再启动服务。每个客户端都要提供相同的值。这个令牌验证的是服务访问权，持有同一个令牌的人不会因此分到不同的文件权限。

| 从哪里调用 | 令牌放在哪里 |
| --- | --- |
| CLI 或本地 MCP 桥接 | 启动客户端进程的环境变量 `REME_API_TOKEN` |
| HTTP 或网络 MCP | 请求头 `X-ReMe-API-Token`，见 [curl 示例](./http_api.md) |

[服务](../../reme/services/base.py)在启动时读取令牌。保留 Python Job 并监听非本机地址时，[启动检查](../../reme/services/access.py)要求配置令牌。跨机器传输时使用可信网络和加密连接，别把令牌写进 URL 或提交到仓库。

## 只发布需要的命令

把下面的配置保存为 `reader.yaml`，新开一个终端启动独立演示实例。`service.jobs` 决定客户端能调用哪些命令，`read_only` 禁止这些命令修改文件。

```yaml
extends: file_system
service:
  port: 2444
  jobs: [health_check, help, shell]
components:
  file_system:
    default:
      read_only: true
```

先在本机建好两个空目录。[只读模式](../../reme/components/file_system/service.py)不会替你创建它们。若前面配置文件的示例还占着 2444 端口，先停掉那个服务。

```bash
mkdir -p .reme-demo-reader/project .reme-demo-reader/session
reme start config=reader.yaml workspace_dir=.reme-demo-reader
```

在另一个终端验证。帮助中应只看到上面三个 Job，第二条会输出 `ok`。最后一条写入应被拒绝。

```bash
reme help port=2444
reme shell port=2444 cmd="echo ok"
reme shell port=2444 cmd="echo test > remefs://project/check.md"
```

## 只让 Shell 读项目目录

上面的 `read_only` 管的是能不能写。要再限制读取范围，在同一份 `reader.yaml` 末尾加上下列内容。`jobs` 要和 `service` 顶格对齐。

```yaml
jobs:
  shell:
    steps:
      - backend: fs_shell_step
        read_paths: [project_dir]
        write_paths: []
```

重启后，试着列出项目目录，再列出会话目录。第一条允许读取项目目录，空目录可能没有输出。第二条应该被拒绝。

```bash
reme shell port=2444 cmd="ls remefs://project"
reme shell port=2444 cmd="ls remefs://session"
```

这里用的是配置里的目录名 `project_dir`。[文件步骤](../../reme/steps/file_system/_base.py)会把它换成工作区路径。它允许读取整个项目根目录下的内容，包括其他项目。这个例子只改了 Shell，如果以后再开放 `search` 或 `python`，也要分别检查它们的范围。

## 为什么帮助里有命令，助手却用不了？

按下面的顺序检查[服务范围](../../reme/core/job_scope.py)。把命令写进帮助或 Skill，不会让助手多出权限。

| 检查项 | 对调用的影响 |
| --- | --- |
| 预设与 `enabled` | `file_system` 提供 `list_context`，`default` 额外加载 `manage_agent`。已加载但禁用的 Job 不执行，也不发布 |
| `exposure` | `internal` 仅内部使用，`http` 可走 HTTP，`tool` 还可作为工具。后台 Job 仅内部，定时 Job 默认内部，流式 Job 不作为 MCP 工具 |
| [`commands`](./configuration.md#commands) | 文件系统为 Shell 和 Python 设置同一份命令白名单。各自的 Step 和当前任务只能进一步收窄范围 |
| `service.jobs` | 只选择已启用且可发布的原始 Job 名。空列表不发布 Job。嵌套调用只能进一步收窄范围 |
| 传输方式 | 网络 MCP 不直接操作客户端的本机路径。上传和下载见[本机传输目录](./integration.md#file-transfers) |
| 批次和路径 | [Context Agent](./context_agent.md) 的 `read_inbox` 属于当前批次。读完清单里所有必需材料后，Shell 和 Python 才能在授权的目标目录内写入。更改工具描述不会扩大授权 |

## 嵌入应用时谁负责资源

如果只用命令行，启动和关闭应用都由服务负责。自己写 Python 程序嵌入 ReMe 时，用 `async with Application(**config)` 管理启动和关闭。要在程序里提供服务，用 `create_service(app)` 选择服务。组件用 `bind()` 声明自己需要什么，步骤用 `Ref` 找到组件。比如先打开存储，再启动文件系统，关闭时顺序相反。

只有受监督的 worker 加载私有管理 Job。重启时先保留重启请求，等 HTTP 确认后再交接。要长期运行服务，见[部署服务](./deployment.md)。换机器前，先按[备份与恢复](./backup.md#scope)核对数据。命令参数见 [Job API](./reference/jobs.md)。
