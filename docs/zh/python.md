# Python CodeAct

[Shell](./shell.md) 找到了三行待办，其中两行是同一件事。用 Python 把相同的待办合并，就能列出两项任务，同时保留每项任务的文件名和行号。

## 先读一行，看看脚本在哪儿运行

以下示例使用服务端 `reme-ai[core]` 提供的 WASI 沙箱。未安装 WASI 时，Python 默认关闭。此时若管理员显式开启[宿主机执行](./python_engine.md)，脚本会以服务账号权限运行，能访问工作区以外的文件。通过 Shell 调用 Python 也一样。

准备好[快速开始的原始笔记](./quick_start.md#notes)。在终端二把下面整段交给 `reme python`。

```bash
reme python <<'PY'
path = "remefs://project/mailer/tue.md"
print(reme.head("-n", "1", path).rstrip())
PY
```

```text
The server accepted mail 42 before the client timed out.
```

[ReMe](../../reme/plugins/file_system/steps/execution.py) 会在独立的 Python 环境里运行这段代码。这个环境叫沙箱。里面已经有 `reme` 对象，可以直接用它读写有权限的文件。不要用本机的 `open()` 打开 `remefs://` 路径，也不能依赖电脑上另外安装的包或者网络。

也可以只开放 `shell`，在 Shell 脚本中用 `python` 或 `python3`。两者使用相同的沙箱和预置的 `reme` 对象，无需 `import reme`。用 `-c` 处理管道数据，或用 `python3 - <<'PY'` 编写[多行脚本](./shell.md)。

![WASI 中的 reme 对象通过 RemeBridge 在授权范围内访问文件系统](../figure/reme5/files.svg)

## Shell 命令在 Python 里怎么写？

`reme.grep("-n", "^TODO ", path)` 执行的就是 ReMe Shell 的 `grep -n '^TODO ' "$path"`。命令名、选项、输出和退出码相同。每个参数单独传一个字符串，数字也写成字符串。用 `stdin=` 传入文本或字节。

| 想做什么 | Python 调用 |
| --- | --- |
| 查看原始字节 | `reme.od("-c", path)` 或 `reme.od("-c", stdin=b"A\n")` |
| 查找文件 | `reme.find(root, "-type", "f", "-name", "*.md").splitlines()` |
| 搜索文件或目录 | `reme.grep("-n", pattern, path)`、`reme.grep("-rn", pattern, root)` |
| 限定文件类型 | `reme.rg("-g", "*.md", pattern, root)` |
| 排序去重 | `reme.sort("-u", stdin=text).splitlines()` |
| 查看选项 | `print(reme.grep("--help"), end="")` |

参数按原样传递。`"*.md"` 可交给 `find -name` 或 `rg -g` 解释，传给 `cat` 则不会自动展开。需要管道、重定向或路径展开时用 [Shell](./shell.md)。Shell 和 Python 共用[命令白名单](./configuration.md#commands)。用 `print(sorted(vars(reme)))` 查看当前脚本可用的方法。条件判断用 `reme.test(...)`，沙箱内不能再启动 Python。

**返回值就是命令的标准输出。** 它是一个保留原始换行的字符串，可以直接用 `result.splitlines()` 分行、用 `json.loads(result)` 解析 JSON，或用 `print(result, end="")` 原样打印。

例如，Shell 里的 `sort -u` 可以直接接 `head -n 2`。在 Python 里，前一条命令的返回值直接传给下一条的 `stdin=`。

```bash
reme python <<'PY'
tasks = reme.sort("-u", stdin="b\na\nb\n")
print(reme.head("-n", "2", stdin=tasks), end="")
PY
```

```text
a
b
```

只在需要判断状态时读取 `reme.exit_code`，它和 Shell 的 `$?` 一样，记住最近一条命令的退出码。例如 `reme.test` 和 `reme.grep("-q", ...)` 的标准输出都是空字符串，退出码为 0 表示条件成立，1 表示不成立。

<a id="counts"></a>

## 零匹配时返回什么？

单文件 `grep -c` 直接返回匹配行数。

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
print(int(reme.grep("-c", "^DONE ", p)))
PY
```

周一只有一行 `TODO`。搜索 `^DONE ` 会打印 `0`，此时 `reme.exit_code` 为 1，脚本可以继续。换成 `^TODO ` 会打印 `1`，退出码为 0。

文件缺失、`xargs` 批处理失败或 `awk` 以非零状态退出时，命令会抛出 `subprocess.CalledProcessError`。脚本默认打印命令的标准错误，并以原退出码结束。捕获异常后可读取 `exc.returncode`、`exc.stderr` 和 `exc.output`。

## 跨文件汇总待办

在[两篇原始笔记](./quick_start.md#notes)所在的目录里，用 `rg` 一次找出所有待办。`hits.splitlines()` 把结果分成多行。`-0` 在文件路径后放一个空字符，`-n` 给正文加上行号。先按 `\0`、再按 `:TODO ` 各切一次，就能保留路径和正文中的其他冒号。

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
hits = reme.rg("-0", "-n", "-g", "*.md", "^TODO ", root)

sources = defaultdict(list)
for row in hits.splitlines():
    path, match = row.split("\0", 1)
    number, task = match.split(":TODO ", 1)
    if task.strip():
        sources[task.strip()].append(path + ":" + number)

print("TODO (%d)" % len(sources))
ranked = sorted(sources, key=lambda task: (-len(sources[task]), task))
for task in ranked[:5]:
    print("%dx" % len(sources[task]), task)
    for ref in sources[task][:3]:
        print("  " + ref)
PY
```

```text
TODO (2)
2x trace message 42
  remefs://project/mailer/mon.md:2
  remefs://project/mailer/tue.md:2
1x test retry with the same message ID
  remefs://project/mailer/tue.md:3
```

`TODO (2)` 代表两项不同的任务。脚本最多显示五项，每项最多列三处出处。要把纯任务清单保存到新文件，运行下面的完整脚本。Python 打印清单，外层 Shell 用 `set -C` 保护已有文件。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
set -C && python3 - <<'PY' > "$dir/todos.txt"
root = "remefs://project/mailer"
hits = reme.rg("-I", "-g", "*.md", "^TODO ", root)
for task in sorted({row[5:].strip() for row in hits.splitlines() if row[5:].strip()}):
    print(task)
PY
SH
```

## 处理大量结果

Python 直接拿到完整文本。单条命令的标准输出和标准错误合计默认最多 8 MiB，超限会报错。Agent 和 SDK 的 64 KiB 预览上限只影响最后展示的内容。只需要计数时可以直接用 `grep -c`，也可以把管道数据交给 Python 汇总。

```bash
reme shell <<'SH'
rg -g '*.md' '^TODO ' remefs://project/mailer |
  python -c 'import sys; print(sum(1 for line in sys.stdin))'
SH
```

```text
3
```

管道输入预算默认为 8 MiB。更大的任务要分批处理。用 `reme download` 下载二进制原件。小文件也可用 `reme.base64("-w", "0", path)`，再用 Python 解码。`cat` 会做文本转码。

## 修改已有笔记 {#edits}

先准备一份练习副本。`cp` 默认可以覆盖已有文件，这里用独占重定向保护同名文件。**如果创建失败，请停止，不要继续修改原有文件。**

```bash
reme shell <<'SH'
set -C && cat remefs://project/mailer/mon.md > remefs://project/mon-practice.txt
SH
```

用 [apply_patch](./memory_files.md#patch) 匹配原文并修改一行，再用 Python 查看新文件的字节数。如果原文已变，重新读取后再决定如何改。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mon-practice.txt
@@
-TODO trace message 42
+DONE trace message 42
*** End Patch
PATCH
reme python <<'PY'
p = "remefs://project/mon-practice.txt"
print(int(reme.stat("-c", "%s", p)))
PY
```

`reme.tee(path, stdin=text)` 会覆盖目标，`reme.tee("-a", path, stdin=text)` 用于追加。要仅新建文件，可用上面的 Shell 重定向或补丁的 Add File。

## 出错后怎么继续？

- **脚本找不到上次的变量。** 每次 `reme python` 都是新的环境。要复用的代码放进同一段脚本，跨次保留的结果写进文件。
- **输出太长。** 先统计再打印，只展示前几项和出处。要看执行详情，在 `reme python` 后、`<<'PY'` 前加 `--json`，查 `metadata.reme_python`。
- **内存不够或超时。** 先缩小目录和文件范围，分批处理。上面的详细报告会保存每处来源，只要数量时改用计数器。[默认限制](../../reme/plugins/file_system/schema/file_system_config.py)包括 256 MiB 内存。脚本失败前写入的文件可能仍在，重试前先检查。
脚本如何调用文件命令、退出码和错误如何返回，见 [Python 执行原理](./python_engine.md)。
