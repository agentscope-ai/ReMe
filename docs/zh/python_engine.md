# Python 执行原理

<a id="python-codeact"></a>
[Shell 管道](./shell_engine.md)可以把三条待办去重成两项。现在换一个问题，**哪项待办在不同日期的笔记里都出现过，证据在哪几行？** 如果先把文本去重，来源就丢了。用 Python 可以在处理每条匹配时保留出处，最后只把需要的结果交给 Agent。

## 一次调用，保留两处证据

使用[体验记忆](./quick_start.md#notes)中的两份原始笔记。这里每份文件代表一天，判断重复的依据是同一项任务出现在不同路径中。同一天写两遍只算一天。

```bash
reme python <<'PY'
root = "remefs://project/mailer"

def first_mentions(day):
    path = f"{root}/{day}.md"
    hits = reme.grep("-n", "^TODO ", path)
    if hits.exit_code not in (0, 1) or hits.truncated:
        raise RuntimeError(hits.stderr or "Incomplete search")
    lines = {}
    for row in hits.splitlines():
        number, task = row.split(":TODO ", 1)
        lines.setdefault(task.strip(), f"{path}:{number}")
    return lines

mon = first_mentions("mon")
tue = first_mentions("tue")
for task in sorted(mon.keys() & tue.keys()):
    print(task, mon[task], tue[task], sep="\n  ")
PY
```

```text
trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
```

`first_mentions` 为每天的每项待办保留第一次出现的位置。`mon.keys() & tue.keys()` 取两天共有的任务。只有 `trace message 42` 同时出现在两份笔记中。

## 代码在哪里执行？

`reme python` 把代码交给运行中的服务。[PythonStep](../../reme/steps/file_system/execution.py) 在本次授权范围内调用文件系统，[PythonRunner](../../reme/components/file_system/python/runner.py) 把代码和 SDK 交给工作进程。[工作进程](../../reme/components/file_system/python/worker.py) 每次都在新的 WASI 环境里运行脚本。WASI 是 WebAssembly 程序访问外部能力的接口。

服务可以复用已预热的工作进程，但每次脚本都有新的变量空间。下一次调用看不到 `mon`。要保留结果，需要显式写入获准访问的工作区文件。

![WASI 中的脚本通过 RemeBridge 访问工作区文件](../figure/reme5/files.svg)

## 两个入口怎样执行同一条命令？

Shell 的 `python` 和 `python3` 都调用同一个 [PythonRunner](../../reme/components/file_system/python/runner.py)。`-c` 后的参数提供代码，管道提供数据。`python - <<'PY'` 提交的静态代码使用相同入口。单独发布 Shell 时也可用，沙箱的命令和路径按[配置](./configuration.md#commands)取交集。

1. [命令表](../../reme/components/file_system/shell/registry.py)定义命令名和选项。Shell 和 Python 共用文件系统的 [`commands`](./configuration.md#commands)。各自的 Step 和当前任务只能进一步限制命令。Shell 运行 `python -c` 时，脚本只能使用两边都允许的命令。条件判断用 `test`，沙箱不能递归启动 Python。
2. [沙箱中的 SDK](../../reme/components/file_system/python/sdk.py) 把 `reme.grep("-n", "^TODO ", path)` 转成参数列表 `["grep", "-n", "^TODO ", path]`，把可选的标准输入单独传递。参数里的空格、美元符号和竖线都按原样保留。
3. [RemeBridge](../../reme/components/file_system/python/rpc.py) 校验请求。[执行器](../../reme/components/file_system/shell/executor.py) 把参数作为独立的字面值交给 [Shell 预检查](../../reme/components/file_system/shell/preflight.py) 和执行流程。路径、命令选项和 `xargs` 的目标仍按当前权限检查。
4. [调用上下文](../../reme/components/file_system/runtime/context.py) 为每条命令分别收集标准输出、诊断信息、退出码和文件改动。沙箱把 [ShellResult](../../reme/schema/shell.py) 的 `stdout` 作为 [CommandResult](../../reme/components/file_system/python/sdk.py) 的字符串值，其余字段作为属性保留。`grep -n` 给每一行加上行号。按 `:TODO ` 切分一次，任务正文中的冒号会原样保留。

## 命令结果和脚本结果有什么区别？

`grep` 无匹配时，`result.exit_code` 是 1，`result == ""`。脚本仍能继续处理下一份笔记。只有脚本打印的内容才进入外层输出。若希望命令的退出码也成为脚本的退出码，可用 `raise SystemExit(result.exit_code)`。

- **截断。** 单条命令和外层脚本分别检查 `truncated`。每次展示默认最多 64 KiB，由标准输出和标准错误共用。用 `grep -c` 先计数，或者通过 Shell 管道将数据传给 `python -c`。Python 会先缓冲管道输入，默认上限为 8 MiB。
- **共享限制。** 同一次脚本的命令共用超时、读写额度和命令数。[默认设置](../../reme/schema/python_execution.py)给沙箱 256 MiB 内存、最多 1,000 次宿主调用，另有[命令及管道限制](../../reme/schema/shell.py)。每次方法调用都不会重置这些限制。
- **文件改动。** 命令的 `changed_paths` 仅记录本次写入。脚本的 `changed_paths` 汇总已提交的更改，即使后续代码失败也可能保留。重试前先检查内容，修改已有文件时使用[版本检查](./python.md#version)。
