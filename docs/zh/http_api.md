# HTTP API

从应用里调用 ReMe，可以直接发 HTTP 请求。本页用 curl 检查服务、查询项目摘要，再上传和下载一份笔记。整个过程无需模型。

## 第一次请求

保持[安装与启动](./installation.md#start)中的文件服务运行。重启时请沿用原来的工作区和存储参数，这样才能查到练习里保存的决定。下面的命令都在终端二执行，这样可以沿用第一行设置的 `base`。服务启用了令牌时，每次请求都要[带上请求头](#token)。

```bash
base=http://127.0.0.1:2333
curl -sS "$base/health_check" -H 'Content-Type: application/json' -d '{}'
```

找到 `"success":true` 和 `"answer":"healthy"`，说明服务已启动。即使没有参数，也要传空对象 `{}`。普通 [Job](../../reme/services/http/routes.py) 使用 `POST /任务名`，参数直接写进 JSON。curl 的 `-d` 会选择 POST。

```bash
curl -sS -w '\n' "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"echo hello"}'

curl -sS -w '\n' "$base/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

第一条返回 `hello`。第二条查项目摘要，结果在 `answer.project.items` 里。新工作区里没有摘要，空数组就是正确结果。要查有哪些接口，用 `GET /openapi.json`。参数怎么填，见 [Job API](./reference/jobs.md)。

<a id="服务设置了令牌怎么办"></a>

## 服务设置了令牌怎么办？ {#token}

先在当前终端设置好服务要求的 `REME_API_TOKEN`。curl 需要显式加上[请求头](../../reme/services/access.py)，后面的每个请求也一样。别把令牌放进 URL。

```bash
curl -sS "$base/health_check" \
  -H "X-ReMe-API-Token: $REME_API_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

## 重启托管服务 {#restart}

托管服务通过[通用 Job 路由](../../reme/services/http/routes.py)发布 `restart_service`。使用 `reme help job=restart_service` 查看参数。HTTP、远程 CLI、MCP 工具 `reme_restart_service` 和获得该工具的 Agent 都调用同一个 [Step](../../reme/steps/system/restart_service.py)。重启需要完整工作区权限，限定路径的调用和上下文采集批次无法执行。

调用 `POST /restart_service` 时，提交完整的 `cli_args` 和 `env`。先从 `POST /health_check` 读取 `metadata.health.run_id`，将它放进 `If-Match` 请求头或 `expected_run_id` 参数。两者同时提供时必须一致。CLI、MCP 和 Agent 使用 `expected_run_id`。实例标识过期、已有重启请求或目标工作区被其他实例占用时，服务返回 409。缺少必需组件时返回 400。主机名为空或端口号超出 1 到 65535 的范围时返回 422。这些情况下原实例都会继续提供服务。

HTTP 202 表示请求已受理。服务会在发完 HTTP 或 MCP 回执后通知监督进程重启。要确认新实例已启动，请在返回的地址和端口上调用 `GET /health_check`，并把新的 `answer.run_id` 放进 `If-Match`。实例匹配时返回 200。如果启动失败，监督进程会用上一次成功的启动参数在原地址恢复一次。恢复后可在原地址查到新的实例标识。如果恢复也失败，监督进程会报告两次错误并退出。

## 返回 200，为什么没读到文件？ {#response}

试着读取一个不存在的文件。`-i` 会把 HTTP 状态码也打出来。

```bash
curl -i -sS "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"cat remefs://project/missing.md"}'
```

服务收到了请求，也执行了 `cat`，所以 HTTP 可以返回 200。但文件没找到，任务失败了。下面只列出这次返回里要看的几个字段。

```json
{
  "success": false,
  "answer": "not found: remefs://project/missing.md\n[Exit code 2]",
  "metadata": {"reme_shell": {"exit_code": 2, "error": {"code": "not_found"}}}
}
```

程序处理普通 [JSON 响应](../../reme/schema/response.py)时，先检查 HTTP 状态，再检查 `success`。成功后再按任务读取 `answer`，它可能是文字，也可能是对象。失败时保留 `answer` 和 `metadata`，方便定位问题。

| 看到什么 | 先查什么 |
| --- | --- |
| 401 | 令牌有没有传，是否与服务一致 |
| 403 | 核对服务地址、Host 和浏览器请求来源 |
| 404 或 405 | 查接口是否开放、路径是否正确、是否使用 POST |
| 422 | 请求体是否为 JSON 对象，无参数时是否传了 `{}` |
| 200 但 `success=false` | 看 `answer`，再查工具错误或 `metadata["reme.job_error"]` |

## 读取流式响应 {#stream}

流式 Job 通过 SSE（`text/event-stream`）返回事件。客户端可以忽略 `: keep-alive` 心跳。完整的流以一条 `data:[DONE]` 结束。判断任务是否成功，还要检查前面的事件有没有报错。

客户端断开或请求被取消时，服务会关闭流，等待后台任务退出后再结束请求，不会补发结束标记。清理期间再次取消请求，服务仍会保留最初的错误或取消原因。此前已经写入工作区的内容会保留。

## 上传一份笔记，再下载核对 {#transfer}

[文件传输](../../reme/services/http/transfer.py)有自己的格式。上传单个文件时，目标路径放在 URL 的 `remefs_path` 参数里，请求体直接放文件内容。下面的目标是 `remefs://project/http-demo.md`，在演示工作区里选一个没用过的名字。

```bash
curl -sS "$base/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

先看 `success`，再看 `answer.files_copied` 和 `answer.files_skipped`。首次上传应为 `1` 和 `0`。重复上传**内容相同**的文件会成功并跳过，两个值变为 `0` 和 `1`。同名文件内容不同时，默认返回 `success=false`，原文件保留。先核对内容，或换个新路径。

下载时发送 JSON，成功后拿到文件原文。首次上传成功后，下面应显示 `Keep one retry`。

```bash
curl -fsS "$base/download" -H 'Content-Type: application/json' \
  -d '{"remefs_path":"remefs://project/http-demo.md"}'
```

本机文件由调用方负责打开。上传已有文件可以把上面的内容换成 `--data-binary @note.md`。需要复制整个目录时，用 [CLI](./integration.md#file-transfers) 更方便，它会处理目录打包和本机路径。

## 接到应用里，怎么区分三种结果？ {#results}

用开头的项目查询举例。如果界面只显示一句“没有记忆”，用户会分不清是还没有摘要，还是这次没查成功。

| 结果 | 应用可以怎么处理 |
| --- | --- |
| 没收到响应，或收到 HTTP 401 | 先查[服务连接和令牌](./troubleshooting.md#connection)。如果刚才发的是写入请求，超时后先读回目标文件再决定要不要重试。 |
| 有响应，`success=false` | 提示这次操作失败，按[响应里的错误信息](#response)处理。不要用失败结果清空界面上已有的摘要。 |
| `success=true`，`answer.project.items` 为空 | 提示“当前查询没有找到可读的项目摘要”。允许用户[换查询条件](./context.md#empty)或打开项目笔记。 |
