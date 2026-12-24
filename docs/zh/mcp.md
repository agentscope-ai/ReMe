# MCP

让助手直接调用 ReMe 工具，可以用 MCP。查摘要、搜笔记或改文件，只需填写服务地址。要在工作区和助手所在的电脑之间传文件，再加一个本地桥接进程。

## 先选连接方式

| 你想做什么 | 选哪种方式 | 客户端要提供什么 |
| --- | --- | --- |
| 查摘要、搜笔记、读写工作区 | 网络 MCP，优先试这个 | 支持 Streamable HTTP，填写服务地址 |
| 还要把电脑上的文件传进传出 | 本地 stdio 桥接 | 能启动 `reme` 进程，并指定一个传输目录 |

两种方式都能连接[快速开始的文件服务](./installation.md#start)。服务已经在运行就直接连接。重启时请沿用原来的工作区和存储设置。

## 方式一 · 填一个地址

在客户端添加 MCP 服务，名字可以填 `reme`，传输方式选 `Streamable HTTP`，地址填下面这一行。

```text
http://127.0.0.1:2333/mcp
```

这里的 `127.0.0.1` 指运行客户端的机器。如果客户端在容器里，要填容器能访问到的服务地址。启用令牌后，在客户端的请求头设置里添加 [`X-ReMe-API-Token`](./runtime.md#token)。

想先确认网络 MCP 通不通，可以从另一个终端直接试。

```bash
reme shell backend=mcp transport=streamable-http host=127.0.0.1 port=2333 cmd="echo hello"
```

## 怎么知道助手真的用上了？

连接后刷新工具列表。先找 `reme_shell`，试着对助手说下面这句话。

> 请调用 ReMe 的 Shell 工具执行 `echo hello`。把工具返回的原文给我。如果没有这个工具，直接告诉我。

展开助手的调用记录。应该能看到一次工具调用，参数如下，结果是 `hello`。只看聊天回复，无法确定助手是否真的调用了工具。

```json
{"cmd":"echo hello"}
```

接下来试一次真实查询。如果你完成过[记忆示例](./quick_start.md#notes)，可以让助手搜周二的记录。

| 任务 | 工具 | 参数 |
| --- | --- | --- |
| 搜原文 | `reme_search` | `{"query":"accepted","path":"remefs://project/mailer"}` |
| 读文件 | `reme_shell` | `{"cmd":"cat remefs://project/mailer/tue.md"}` |
| 查项目决定 | `reme_list_context` | `{"type":"project","project_name":"mailer"}` |

客户端可能给工具名加前缀，以实际列表为准。查到笔记却没有摘要时，先确认[写过项目摘要](./quick_start.md#summary)。想排除客户端设置的影响，在终端用同一个 MCP 地址查询。

```bash
reme list_context backend=mcp transport=streamable-http host=127.0.0.1 port=2333 \
  type=project project_name=mailer
```

## 方式二 · 允许传输本机文件 {#stdio}

网络 MCP 能读写 ReMe 工作区，但看不到你电脑上的下载目录。要传文件，在客户端所在的机器上准备一个专用目录，执行下面两行，记下输出的两个绝对路径。

```bash
command -v reme
mkdir -p "$HOME/reme-transfers" && (cd "$HOME/reme-transfers" && pwd -P)
```

在客户端新增 stdio 服务。下面展示命令和参数两个字段，外层格式依客户端而定。替换示例中的两个路径，别把整个主目录开放给助手。

```json
{
  "command": "/opt/reme/bin/reme",
  "args": ["mcp", "host=127.0.0.1", "port=2333", "transfer_dir=/home/me/reme-transfers"]
}
```

客户端负责启动[桥接进程](../../reme/services/mcp/bridge.py)。它转发普通工具调用，并在服务允许时增加 `reme_upload` 和 `reme_download`。服务有令牌时，给这个进程设置 `REME_API_TOKEN`。

比如，要把周二的笔记下载到刚才的目录，调用 `reme_download` 时传下面的参数。把本地路径换成刚才的实际目录，文件名选一个没用过的。

```json
{"remefs_path":"remefs://project/mailer/tue.md","local_path":"/home/me/reme-transfers/tue.md"}
```

## 连接失败时先看哪里？

- **连不上。** 先运行 `reme health_check`。再查[服务设置](../../reme/services/http/server.py)里的 `mcp_enabled` 和 `mcp_path`。默认网络地址以 `/mcp` 结尾。
- **HTTP 能用，MCP 找不到工具。** 查[开放范围](./runtime.md)。只有允许作为工具使用的非流式 Job 才能出现在 [MCP 列表](../../reme/services/mcp/tools.py)里。网络连接看不到本机传输工具是正常的。
- **本机传输失败。** 检查目录是否存在、路径是否为绝对路径、目标是否在[允许的目录](../../reme/components/client/transfer.py)内。

## 同一条命令，终端有结果，助手却查不到？ {#compare}

用同一个已知路径做对照。例如，完成[记忆练习](./quick_start.md#notes)后，在终端执行下面这条命令，再让助手用 `reme_shell` 运行引号里的内容。

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

- **两边都能读到同一句话。** 文件可见。若查不到项目决定，检查[摘要是否已写入](./quick_start.md#summary)，再核对传给工具的项目名。
- **只有终端能读到。** 先查客户端里的服务地址和端口，再核对[工具与路径权限](./runtime.md)。尤其注意容器里的 `127.0.0.1` 指向容器自己。
- **两边都读不到。** 回到[工作区检查](./troubleshooting.md#workspace)，确认服务是否仍在用练习时的数据目录。
