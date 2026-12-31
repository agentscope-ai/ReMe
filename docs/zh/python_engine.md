# Python 执行原理

<a id="python-codeact"></a>

这里的 Python 运行在文件工具内部。要在自己的服务进程里发起 Job 调用，请看[嵌入 Python 应用](./embedding.md)。
[Shell 管道](./shell_engine.md)能数出两项不同的待办。要找出**哪一项连续两天出现**，还要保留文件名和行号。

## 一次调用，保留两处证据

使用[体验记忆](./quick_start.md#notes)中的两份原始笔记。这里每份文件代表一天，判断重复的依据是同一项任务出现在不同路径中。同一天写两遍只算一天。

```bash
reme python <<'PY'
root = "remefs://project/mailer"

def first_mentions(day):
    path = f"{root}/{day}.md"
    hits = reme.grep("-n", "^TODO ", path)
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

`reme python` 通过服务的 [PythonStep](../../reme/plugins/file_system/steps/execution.py) 检查授权。[PythonRunner](../../reme/plugins/file_system/components/file_system/python/runner.py) 把代码和 SDK 交给[工作进程](../../reme/plugins/file_system/components/file_system/python/worker.py)，每次在新的 WASI 环境执行。WASI 是 WebAssembly 程序访问外部能力的接口。

以上示例使用 `reme-ai[core]` 提供的 WASI 运行环境。缺少该依赖时，Python 默认关闭。只有在完全信任调用者和脚本时，才考虑显式设置 `allow_host_python=true`。在没有 WASI 的环境中，这会让脚本直接以服务账户的权限运行，能访问工作区外的文件。

进程可以复用，变量不会保留。下次要用 `mon` 的结果，先写入获准访问的文件。

![WASI 中的脚本通过 RemeBridge 访问工作区文件](../figure/reme5/files.svg)

## 两个入口怎样执行同一条命令？

Shell 的 `python`、`python3` 和独立的 `reme python` 共用同一个执行器。`python -c` 用参数传代码，管道传数据。`python - <<'PY'` 可以传多行静态代码。

1. [命令表](../../reme/plugins/file_system/components/file_system/shell/registry.py)定义命令名和选项。配置了 Python Job 时，即使客户端只看得见 Shell，脚本仍受[两边的限制](./runtime.md#reader)。条件判断用 `test`，脚本不能递归启动 Python。
2. [沙箱中的 SDK](../../reme/plugins/file_system/components/file_system/python/sdk.py) 把 `reme.grep("-n", "^TODO ", path)` 转成参数列表 `["grep", "-n", "^TODO ", path]`，把可选的标准输入单独传递。参数里的空格、美元符号和竖线都按原样保留。
3. [RemeBridge](../../reme/plugins/file_system/components/file_system/python/rpc.py) 校验请求。[执行器](../../reme/plugins/file_system/components/file_system/shell/executor.py) 把参数作为独立的字面值交给 [Shell 预检查](../../reme/plugins/file_system/components/file_system/shell/preflight.py) 和执行流程。路径、命令选项和 `xargs` 的目标仍按当前权限检查。
4. [调用上下文](../../reme/plugins/file_system/runtime/context.py) 把 [ShellResult](../../reme/plugins/file_system/schema/shell.py) 中的标准输出交给脚本，单独传递标准错误、退出码和错误类型。`reme.grep` 直接返回普通字符串，写入路径和耗时留在外层 Job 的元数据里。

## 命令结果和脚本结果有什么区别？

`reme.exit_code` 和 Shell 的 `$?` 一样，记录上一条命令的退出码。`grep` 没有匹配时返回空字符串，退出码为 1，脚本仍可继续。用 `raise SystemExit(reme.exit_code)` 把这个状态传给外层。文件缺失等执行错误会抛出 `subprocess.CalledProcessError`。未捕获时，脚本输出命令的标准错误并以原退出码结束。

- **输出限制。** 每条命令返回给 Python 的标准输出和标准错误合计默认最多 8 MiB（`max_pipe_bytes`）。超限时整次调用失败。CLI 和直接 HTTP 请求同样使用这个上限。外层 Agent 和 SDK 的预览默认最多 64 KiB（`display_bytes`）。
- **共享限制。** 同一次脚本的命令共用超时、读写额度和命令数。[默认设置](../../reme/plugins/file_system/schema/file_system_config.py)给沙箱 256 MiB 内存、最多 1,000 次宿主调用，另有[命令及管道限制](../../reme/plugins/file_system/schema/file_system_config.py)。每次方法调用都不会重置这些限制。
- **写入。** 即使脚本随后失败，外层 Job 的 `changed_paths` 也会列出已提交的路径。重试前先读回文件，参见[编辑示例](./python.md#edits)。
