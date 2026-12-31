# HTTP API

## 发送请求

启动[文件服务](./installation.md#start)。把 JSON 对象 POST 到 `/jobs/{name}`，没有参数也要发送 `{}`。

```bash
base=http://127.0.0.1:2333
curl -sS "$base/jobs/health_check" -H 'Content-Type: application/json' -d '{}'
curl -sS "$base/jobs/help" -H 'Content-Type: application/json' -d '{"name":"list_context"}'
curl -sS "$base/jobs/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

先检查 `answer.ready`，再到 `answer.project.items` 中查看[项目摘要](./quick_start.md#summary)。新工作区可能返回空列表。

查询单个 Job 时，`help` 返回可直接调用的短名 `name` 和标明来源的 `full_name`。例如，`shell` 的来源标识是 `file-system.shell`，请求路径为 `/jobs/shell`。

## 口令验证 {#token}

如果服务端配置了 `REME_TOKEN`，每个请求都要携带这个请求头，包括文件传输。

```bash
curl -sS "$base/jobs/health_check" \
  -H "Authorization: Bearer $REME_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

## 重启工作进程 {#restart}

托管服务默认将 `manage_service` 设为内部 Job。在启动目录调用下列本地守护进程命令。若启动时指定了其他工作区，带上相同的 `workspace.root`。

```bash
reme daemon status
reme daemon restart
reme health_check --json
```

不带参数重启时，守护进程沿用上次成功启动的参数。每次重启或故障恢复时，应用都会重新读取指定的 YAML。预检失败时，原工作进程继续服务。

只对受信任的管理员启用 `jobs.manage_service.expose=true`。向 `POST /jobs/manage_service` 发送 `{"action":"get_launch"}`，获取 `env`、`cli_args` 和 `worker_id`。如果只想改一项，先修改返回值，再把**修改后的整组参数**和 `"action":"restart"` 一起提交。将返回的 `worker_id` 填入 `expected_worker_id`，可以避免重启已更新的工作进程。

- 两组参数分别处理。省略就沿用，传入就整组替换，传入 `{}` 就清空这一组。
- `cli_args` 包含所选的 `config` 和命令行指定的工作区参数。需要继续使用的参数要一并传回。更换工作区需要先停止守护进程再启动。
- `env` 只包含允许修改的环境变量。`PATH` 等其他进程变量保持不变。要保留已脱敏的值，原样传回 `{"keep":true}`。重启时不能关闭认证。

HTTP 202 表示请求已受理。新工作进程就绪后，守护进程才会记住这次的参数。等到 `"ready":true` 且 `worker_id` 已改变，再确认切换成功。

如果原工作进程停止后才发现新端口被占用，恢复时会丢弃这次失败的启动参数。如果端口写在 YAML 里，每次重试仍会读取该端口。重试耗尽后服务保持离线。释放端口或修正 YAML 后，在同一工作区运行 `reme daemon restart`。

## 检查执行结果 {#response}

检查 HTTP 状态码和 `success`。业务结果在 `answer`，诊断信息在 `metadata`。错误可能包含 `metadata.error.code`。Shell 的退出码和截断状态在 `metadata.reme_shell` 中。互斥组忙时返回 HTTP 409。写入失败后先确认目标状态，再决定是否重试。

## 读取事件流 {#stream}

```bash
curl -N "$base/jobs/version" -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' -d '{}'
```

每个 SSE `data:` 行携带一个事件对象。最后的 `done` 事件在 `data` 中给出完整响应。忽略心跳注释。连接在 `done` 前断开时，结果未知。普通 JSON 请求也调用同一个 Job。

## 增加 HTTP 和 WebSocket 路由 {#routes}

要为自己的应用提供 `GET /api/ready` 或双向消息，见[自定义 HTTP 和 WebSocket 路由](./routes.md)。这些地址由应用注册，调用 ReMe 默认服务时使用上面的 Job 接口。

## 上传一份笔记，再下载核对 {#transfer}

[文件传输](../../reme/plugins/file_system/transfer/http.py)有自己的格式。上传单个文件时，目标路径放在 URL 的 `remefs_path` 参数里，请求体直接放文件内容。下面的目标是 `remefs://project/http-demo.md`，在演示工作区里选一个没用过的名字。

```bash
curl -sS "$base/jobs/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

先看 `success`，再看 `answer.files_copied` 和 `answer.files_skipped`。首次上传应为 `1` 和 `0`。重复上传**内容相同**的文件会成功并跳过，两个值变为 `0` 和 `1`。同名文件内容不同时，默认返回 `success=false`，原文件保留。先核对内容，或换个新路径。

下载时发送 JSON，成功后拿到文件原文。首次上传成功后，下面应显示 `Keep one retry`。

```bash
curl -fsS "$base/jobs/download" -H 'Content-Type: application/json' \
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
