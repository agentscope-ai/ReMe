# HTTP API

如果你在写脚本、做网页后端，或者想把 ReMe 接进已有服务，可以直接发 HTTP 请求。下面用 curl 试一次，从检查服务到下载笔记，全程不需要配置模型。

## 第一次请求

按[安装与启动](./installation.md)在终端一运行 `reme start config=file_system`。下面的命令在终端二执行，假设本机服务没有设置令牌。

```bash
base=http://127.0.0.1:2333
curl -sS "$base/health_check" -H 'Content-Type: application/json' -d '{}'
```

找到 `"success":true` 和 `"answer":"healthy"`，说明服务已启动。即使没有参数，也要传空对象 `{}`。普通 [Job](../../reme/services/http/routes.py) 使用 `POST /任务名`，参数直接写进 JSON。curl 的 `-d` 会选择 POST。

```bash
curl -sS "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"echo hello"}'

curl -sS "$base/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

第一条返回 `hello`。第二条查项目摘要，结果在 `answer.project.items` 里。新工作区里没有摘要，空数组就是正确结果。要查有哪些接口，用 `GET /openapi.json`。参数怎么填，见 [Job API](./reference/jobs.md)。

## 服务设置了令牌怎么办？

先在当前终端设置好服务要求的 `REME_API_TOKEN`。curl 需要显式加上[请求头](../../reme/services/access.py)，后面的每个请求也一样。别把令牌放进 URL。

```bash
curl -sS "$base/health_check" \
  -H "X-ReMe-API-Token: $REME_API_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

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
| 200 但 `success=false` | 看 `answer`，再查工具错误或 `metadata["reme.job_error"]` |

## 上传一份笔记，再下载核对 {#transfer}

[文件传输](../../reme/services/http/transfer.py)有自己的格式。上传单个文件时，目标路径放在 URL 的 `remefs_path` 参数里，请求体直接放文件内容。下面的目标是 `remefs://project/http-demo.md`，在演示工作区里选一个没用过的名字。

```bash
curl -sS "$base/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

确认上传成功且文件没有被跳过，再下载。下载时发送 JSON，成功后拿到的是文件原文。下面直接显示在终端里，应该看到 `Keep one retry`。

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
