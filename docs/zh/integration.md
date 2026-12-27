# CLI

在终端里用 `reme` 给运行中的服务发命令。自己操作时，安装 ReMe 就可以。想让助手也能通过终端查笔记，再给它[安装 `reme-cli` Skill](./quick_start_agent.md#skill)。

<a id="tasks"></a><a id="choose"></a>
可以按任务[查找操作步骤](./guide.md#tasks)，也可以看看[如何用 CLI、MCP 和 HTTP 查询同一份摘要](./guide.md#choose)。

## 先确认连的是哪个服务

保持[文件服务](./installation.md#start)运行，在终端二运行以下命令。第一条命令检查当前工作区的守护进程。

```bash
reme daemon status
reme health_check
reme help name=shell
reme shell cmd="echo hello"
```

看到 `"ready": true`，说明服务已启动。`reme help name=shell` 列出当前服务对 `shell` 的说明和参数。最后一条打印 `hello`，说明服务确实执行了命令。要看所有开放的命令，运行 `reme help`。

本机有多个服务时，每次调用都要指定目标地址和端口。服务设置了令牌时，先在客户端环境设置相同的 [`REME_TOKEN`](./runtime.md#token)。

```bash
reme health_check --url http://127.0.0.1:2333
reme version --url http://127.0.0.1:2333
```

## 命令和参数怎么写？

`reme` 后面跟要做的事，ReMe 把它叫作 Job。再往后，每个参数写成 `名字=值`。整段文字里有空格、管道符或通配符时，加上引号，让它作为一个参数传给 ReMe。

```bash
reme list_context type=project project_name=mailer
reme shell cmd='echo "Keep one retry" | grep retry'
```

第一条问“邮件项目的决定是什么”。没有写过项目摘要时，`project.items` 为空也正常。第二条直接处理传入的文字，应该输出 `Keep one retry`。

## 多行脚本怎么传？ {#stdin}

把下面整段复制进终端，包括最后一行的 `SH`。开头的 `'SH'` 加了引号，所以 `$note` 会留给 ReMe 的 Shell 处理。

```bash
reme shell <<'SH'
note="Keep one retry"
echo "$note" | grep retry
SH
```

如果脚本已经存在本机，直接用 `<` 读进去。下面两行各自独立，文件名换成你自己的。执行补丁前先检查它会改哪些文件。

```bash
reme python < script.py
reme apply_patch < changes.patch
```

[标准输入](../../reme/app/services/cli/commands.py)只在你没填对应参数时才会用到。`shell` 读 `cmd`，`python` 读 `code`，`apply_patch` 读 `patch`，`manage_agent action=update_task` 读 `task`。输入要是非空的 UTF-8 文本，最多 32 MiB。执行时还要遵守各工具自己的限制。

## 怎么让脚本判断是否成功？

```bash
reme shell cmd="echo hello" --json
```

默认只打印 `hello`。使用默认 HTTP 连接并加上 `--json`，就能看到完整的响应。先看 `success`，再看 `answer`。Shell 的退出码、错误和输出是否截短分别在 `metadata.reme_shell` 的 `exit_code`、`stderr` 和 `truncated` 里。

[CLI](../../reme/app/services/cli/output.py) 会把执行结果反映在进程退出码上。比如 `grep` 没匹配到时返回 `1`，文件不存在时返回 `2`。**两种情况的 `success` 都是 `false`**。脚本要区分这两种结果时，保留失败分支的 JSON，再看 [Shell 的诊断信息](./shell.md#exit)。连接失败时可能只有标准错误。

加上 `--stream` 请求 [SSE](./http_api.md#stream)。中间事件输出到标准错误，最后的 `done` 事件给出完整结果。使用 Python 时参见[嵌入示例](./runtime.md)。

## 上传和下载文件 {#file-transfers}

下面在本机建一个临时目录，写一份笔记，上传到工作区，再下载回来对比。在演示工作区运行，目标文件名要还没用过。

```bash
dir=$(mktemp -d)
dir=$(cd "$dir" && pwd -P)
printf '%s\n' 'Keep one retry' > "$dir/note.md"
reme upload local_path="$dir/note.md" remefs_path=remefs://project/cli-demo.md
reme download remefs_path=remefs://project/cli-demo.md local_path="$dir/copy.md"
diff "$dir/note.md" "$dir/copy.md"
```

`local_path` 是 CLI 所在电脑的绝对路径，`remefs_path` 是服务工作区里的路径。首次传输时，两份回执都应是 `files_copied=1`、`files_skipped=0`。同名文件内容相同时会跳过，内容不同时默认拒绝覆盖。`diff` 成功且无输出表示两份内容一致。确定要替换旧文件时才加 `overwrite=true`。

## 什么时候用本地命令？

```bash
reme run config=file_system workspace.root=.reme-version-check version
```

[这条命令](../../reme/app/services/cli/commands.py)在本机运行一次 `version` 就退出。这里特意用了另一个工作区，避免和正在运行的服务争用目录。要查已经启动的服务版本，用 [`reme version`](../../reme/app/services/cli/commands.py)。

## 换个入口调用 {#http-api}

助手能调用工具时，用 [MCP](./mcp.md)。要从程序发请求，用 [HTTP API](./http_api.md)。连到同一个服务、使用相同权限时，三个入口都能查询同一份项目摘要。

![三种入口查询同一份摘要](../figure/reme5/hub.svg)
