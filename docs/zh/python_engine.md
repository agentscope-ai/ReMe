# Python CodeAct

[Shell 管道](./shell_engine.md)可以把三条待办去重成两项。现在换一个问题，**哪项待办在不同日期的笔记里都出现过，证据在哪几行？** 如果先把文本去重，来源就丢了。用 Python 可以在处理每条匹配时保留出处，最后只把需要的结果交给 Agent。

## 一次调用，保留两处证据

使用[体验记忆](./quick_start.md#notes)中的两份原始笔记。这里每份文件代表一天，判断重复的依据是同一项任务出现在不同路径中。同一天写两遍只算一天。

```bash
reme python <<'PY'
root = "remefs://project/mailer"
sources = {}
for hit in reme.iter_grep("^TODO ", root, glob="*.md", page_size=2):
    task = hit.text[5:].strip()
    sources.setdefault(task, {}).setdefault(hit.path, hit.line)

for task, files in sorted(sources.items()):
    if len(files) > 1:
        print(task)
        for path, line in sorted(files.items()):
            print(f"  {path}:{line}")
PY
```

```text
trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
```

外层字典按任务文本分组，内层字典只保留每份文件中第一次命中的行号。第二项待办只出现在周二，因此没有输出。脚本按去掉首尾空白后的文本精确比较。同义改写会产生不同的键。

## 代码在哪里执行？

`reme python` 把代码交给运行中的服务。[PythonStep](../../reme/steps/file_system/execution.py) 在本次授权范围内调用文件系统，[PythonRunner](../../reme/components/file_system/python/runner.py) 把代码和 SDK 交给工作进程。[工作进程](../../reme/components/file_system/python/worker.py) 每次都在新的 WASI 环境里运行脚本。WASI 是 WebAssembly 程序访问外部能力的接口。

服务可以复用已预热的工作进程，但每次脚本都有新的变量空间。下一次调用看不到 `sources`。要保留结果，需要显式写入获准访问的工作区文件。

![WASI 中的脚本通过 RemeBridge 访问工作区文件](../figure/reme5/files.svg)

## Python 怎样读到笔记？

1. **先告诉 ReMe 要查什么。** 脚本在隔离环境（沙箱）里运行。普通的 `open()` 打不开 `remefs://` 路径，所以脚本用内置的 [`reme` 对象](../../reme/components/file_system/python/sdk.py)把要执行的操作和参数发给 ReMe。
2. **检查能不能查。** [RemeBridge](../../reme/components/file_system/python/rpc.py) 先检查请求格式和调用次数。服务开放了这个方法、你也有权使用，才能继续。[记忆文件系统](./memory_fs.md)还会逐个检查文件路径。
3. **把出处和正文分开交给脚本。** [ReMe](../../reme/components/file_system/python/iterators.py) 和 `rg` 用同一套方法搜索。每找到一行，就分别给出文件路径 `path`、行号 `line` 和正文 `text`。即使路径里有冒号，脚本也不用猜该从哪儿拆开。
4. **读完一页再拿下一页。** 这里 `page_size=2`，第一页拿两条，第二页拿剩下的一条。ReMe 用一个临时标记（游标）记住读到了哪里。这次调用一结束，标记就失效。助手只看到脚本最后打印的结果。

## 分页能节省多少内存？

如果一页内容打包后达到 256 KiB，ReMe 会提前换页。分页能减少每次传进来的数据，但脚本里的 `sources` 仍会随着任务和文件的增加而变大。如果只想知道某条待办在不在，找到第一条就可以退出循环。

| 任务 | 选择 | 需要注意 |
| --- | --- | --- |
| 预览几条命中 | `reme.grep(..., limit=5)` | 检查 `.truncated`，避免把预览当作总数 |
| 汇总所有匹配 | `reme.iter_grep(...)` | 每页拿得越少，通常就要多问 ReMe 几次 |
| 遍历目录或大文件 | `reme.iter_find(...)`、`reme.iter_lines(...)` | 边读边处理，避免先转成完整列表 |

## 运行结束后，什么会保留？

[默认情况下](../../reme/schema/python_execution.py)，Python 沙箱最多使用 256 MiB 内存。脚本每次向外面的 ReMe 请求数据或操作，算一次调用（RPC）。一次执行最多调用 1,000 次，翻页也算。读取、写入、管道和显示还有各自的[上限](../../reme/schema/shell.py)。

- **显示被截断。** 单独执行时，检查 `truncated` 和 `exit_code`。减少打印量，把汇总放在脚本里完成。
- **超时或取消。** 服务端控制整次调用的时限，包括等待文件操作的时间。Runner 关闭仍在使用的迭代器，丢弃未正常返回的工作进程。Python 作为管道中的一级运行时，下游也可以[提前停止读取](../../tests/unit/test_shell_extensions.py)。
- **已经写入文件。** 沙箱结束会清除变量，已提交的文件修改仍可能保留。重试前先核对 `changed_paths` 和目标内容。更新已有笔记时可以携带 `expected_version`，见[Python 文件操作示例](./python.md)。
