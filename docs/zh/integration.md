# CLI

如果助手能运行终端命令，先用 CLI。保持 ReMe 服务运行，按[接入你的 Agent](./quick_start_agent.md#skill)给 Harness 安装 `reme-cli` Skill。助手就能根据任务选择命令，通过 Bash 等终端工具执行。

## 想用 ReMe 做什么？ {#tasks}

| 手头的事 | 从哪里开始 | 怎么知道做对了 |
| --- | --- | --- |
| 让助手记住项目约定 | [接入 Agent](./quick_start_agent.md)，在新会话里让它读回原文 | 能给出约定和保存路径 |
| 写一份笔记，过几天再找回来 | [选工作区](./file_system.md) → [写笔记](./memory_files.md) → [搜索](./memory_search.md) | 打开命中的文件，能看到刚写的那句话 |
| 从几百份笔记里找出重复待办 | 用 [Shell](./shell.md) 找到原文，再用 [Python](./python.md) 按任务内容去重 | 能说清每项任务来自哪些文件 |
| 自动整理真实对话 | [配置模型](./model_config.md) → [选择会话目录](./connector.md#start) → [查询最近的摘要](./context.md#recent) | 在摘要里找到刚才的决定，能回到原始对话 |
| 让多个会话共用项目决定 | [绑定项目目录](./project_memory.md#bind)，再看[整理进度](./manage_agent.md#status) | [项目摘要](./project_memory.md#verify)里出现新决定 |
| 把服务搬到另一台机器 | 先[备份和试恢复](./backup.md)，再[部署](./deployment.md) | 能读回一份旧笔记，原来的权限仍然生效 |

已有服务但命令报错？从[常见问题](./troubleshooting.md)查起。只想查参数？直接看 [Job API](./reference/jobs.md)。

## 先选一个入口 {#choose}

假设三个客户端都要查 `mailer` 的项目决定。服务只需启动一次。根据你在哪里提问，选下面一行就行。

| 在哪里用 | 怎样查同一份摘要 | 去哪里看结果 |
| --- | --- | --- |
| 自己的终端 | `reme list_context type=project project_name=mailer` | 在输出里找 `project.items` |
| [支持 MCP 的助手](./mcp.md) | 让它调用 `reme_list_context`，传入 `{"type":"project","project_name":"mailer"}` | 展开工具调用，核对返回的摘要和路径 |
| [自己的应用](./http_api.md) | 向 `/list_context` 发送 POST 请求，正文用上面同一份 JSON | 先检查 `success`，再读 `answer.project.items` |

新工作区还没有项目摘要，看到空列表很正常。想先验证命令能跑通，下面的 `echo hello` 不依赖任何笔记。

## 先确认连的是哪个服务

[安装 ReMe](./installation.md) 后，在终端一启动文件服务。已经启动过就直接用它。下面的检查不需要模型，也不用准备笔记。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

在终端二激活同一个 Python 环境，依次执行下面三条命令。

```bash
reme health_check
reme help job=shell
reme shell cmd="echo hello"
```

看到 `healthy`，说明服务已启动。第二条列出当前服务对 `shell` 的说明和参数。最后一条打印 `hello`，说明服务确实执行了命令。要看所有开放的命令，运行 `reme help`。

默认地址是 `127.0.0.1:2333`。如果电脑上有多个服务，把地址写在每次调用里。服务设置了令牌时，先在客户端环境设置相同的 [`REME_API_TOKEN`](./runtime.md#token)。

```bash
reme health_check host=127.0.0.1 port=2333
reme version port=2333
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

[标准输入](../../reme/services/cli/stdin.py)只在你没填对应参数时才会用到。`shell` 读 `cmd`，`python` 读 `code`，`apply_patch` 读 `patch`，`manage_agent action=update_task` 读 `task`。输入要是非空的 UTF-8 文本，最多 32 MiB。执行时还要遵守各工具自己的限制。

## 怎么让脚本判断是否成功？

```bash
reme shell cmd="echo hello" cli_json=true
```

平时只看到 `hello`。加上 `cli_json=true`，普通命令会返回完整 JSON。先看 `success`，再看 `answer`。Shell 的退出码、错误和输出是否截短，分别在 `metadata.reme_shell` 的 `exit_code`、`stderr` 和 `truncated` 里。

[CLI](../../reme/services/cli/output.py) 遇到执行失败时仍会返回非零退出码。即使开启 JSON 输出，脚本也要处理失败分支。[HTTP API](./http_api.md#response) 有一份文件不存在的返回示例。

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

`local_path` 是运行 CLI 的电脑上的绝对路径。`remefs_path` 是服务工作区里的路径。先看回执中的 `files_copied` 和 `files_skipped`，确认没有跳过文件。`diff` 成功且没有输出，说明内容一致。确定要替换旧文件时才加 `overwrite=true`。

## 什么时候用本地命令？

```bash
reme start config=file_system job=version workspace_dir=.reme-version-check
```

[这条命令](../../reme/services/cli/local.py)在本机运行一次 `version` 就退出。这里特意用了另一个工作区，避免和正在运行的服务争用目录。要查已经启动的服务版本，用 [`reme version`](../../reme/services/cli/remote.py)。

## 换个入口调用 {#http-api}

助手能调用工具时，用 [MCP](./mcp.md)。要从程序发请求，用 [HTTP API](./http_api.md)。连到同一个服务、使用相同权限时，三个入口都能查询同一份项目摘要。

![三种入口查询同一份摘要](../figure/reme5/hub.svg)
