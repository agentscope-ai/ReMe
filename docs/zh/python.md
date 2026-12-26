# Python CodeAct

[Shell](./shell.md) 找到了三行待办，其中两行是同一件事。用 Python 把相同的待办合并，就能列出两项任务，同时保留每项任务的文件名和行号。

## 先读一行，看看脚本在哪儿运行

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

[ReMe](../../reme/steps/file_system/execution.py) 会在独立的 Python 环境里运行这段代码。这个环境叫沙箱。里面已经有 `reme` 对象，可以直接用它读写有权限的文件。不要用本机的 `open()` 打开 `remefs://` 路径，也不能依赖电脑上另外安装的包或者网络。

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

退出码和诊断信息保存在原始返回值上。先检查 `result.exit_code`、`result.stderr` 和 `result.truncated`，再处理文本。`strip()`、字符串拼接和 JSON 序列化只保留文本。`grep -q` 匹配成功时返回空字符串，退出码为 0。没有匹配时也返回空字符串，退出码为 1。命令退出码非零时脚本仍可继续执行。

<a id="counts"></a>

## 零匹配时返回什么？

下面用 `grep -c` 统计一份文件的匹配行数。空结果也有明确的计数。只有文件确实不存在时才输出 `MISSING`。

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
r = reme.grep("-c", "^DONE ", p)
if (r.error or {}).get("code") == "not_found":
    print("MISSING")
elif r.exit_code in (0, 1) and not r.truncated:
    print(int(r))
else:
    raise RuntimeError(r.stderr or "Incomplete count")
PY
```

周一的原始笔记只有 `TODO`，所以脚本打印 `0`。把 `^DONE ` 换成 `^TODO ` 可以看到 `1`。换成不存在的文件时才会显示 `MISSING`。

文件存在而零匹配时，`r` 是 `"0\n"`，`r.exit_code` 为 `1`。正则错误和文件缺失都可能返回 `2`，要检查具体的 `r.error`。直接使用字符串 `r`，它没有 `stdout` 属性。脚本处理完非零退出码后仍可以正常结束。

## 跨文件汇总待办

在[两篇原始笔记](./quick_start.md#notes)所在的目录里，用 `rg` 一次找出所有待办。`hits.splitlines()` 把结果分成多行。`-0` 在文件路径后放一个空字符，`-n` 给正文加上行号。先按 `\0`、再按 `:TODO ` 各切一次，就能保留路径和正文中的其他冒号。

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
hits = reme.rg("-0", "-n", "-g", "*.md", "^TODO ", root)
if hits.exit_code not in (0, 1) or hits.truncated:
    raise RuntimeError(hits.stderr or "Incomplete search")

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

`TODO (2)` 表示共有两项不同的待办。第一项出现了两次，可以根据路径和行号回到原文。脚本只打印前五项，每项最多列三处出处。若要把去重后的待办保存到新文件，将下面的代码追加到同一段脚本中。

```python
report = "\n".join(sorted(sources)) + "\n"
saved = reme.tee("--create-only", root + "/todos.txt", stdin=report)
if saved.exit_code:
    raise RuntimeError(saved.stderr)
```

## 处理大量结果

每条命令的标准输出和标准错误默认共享 64 KiB 的显示上限。`truncated=True` 表示输出不完整。只统计行数可在命令中直接用 `grep -c`。需要自己计算时，可以在最终展示前把数据交给 Python。

```bash
reme shell <<'SH'
rg -g '*.md' '^TODO ' remefs://project/mailer |
  python -c 'import sys; print(sum(1 for line in sys.stdin))'
SH
```

```text
3
```

管道的输入上限默认为 8 MiB。更大的任务要分批处理。读取二进制原件可用 `reme download`。对小文件还可以用 `reme.base64("-w", "0", path)`，确认命令成功、输出完整后再用 Python 解码。`cat` 会做文本转码。

## 修改已有文件 {#version}

先复制周一的笔记，保留原件。默认的 `cp` 会保护已有目标，遇到同名文件请换个文件名，两段代码一起改。

```bash
reme python <<'PY'
source = "remefs://project/mailer/mon.md"
draft = "remefs://project/mon-practice.txt"
copied = reme.cp(source, draft)
if copied.exit_code:
    raise RuntimeError(copied.stderr)
print(reme.head("-n", "1", draft).rstrip())
PY
```

局部修改优先用 [apply_patch](./memory_files.md)。需要改写全文时，先用 `reme.stat("--json", path)` 取版本，再读正文。`checked` 在拼接字符串之前检查执行状态，避免把截断的正文写回文件。如果有人抢先保存，`--expected-version` 会阻止覆盖。这时重新读文件，合并改动后再提交。

```bash
reme python <<'PY'
import json

def checked(text):
    if text.exit_code or text.truncated:
        raise RuntimeError(text.stderr or "Incomplete output")
    return text

path = "remefs://project/mon-practice.txt"
version = json.loads(checked(reme.stat("--json", path)))["version"]
body = checked(reme.cat(path))
if not body.startswith("# Monday\n"):
    updated = "# Monday\n\n" + body
    saved = reme.tee("--expected-version", version, path, stdin=updated)
    if saved.exit_code:
        raise RuntimeError(saved.stderr)
print(checked(reme.head("-n", "1", path)).rstrip())
PY
```

普通 `tee` 默认覆盖。只新建用 `--create-only`，追加用 `-a`。写入时要看 `exit_code` 和 `changed_paths`，即使写入失败也可能已有回显。补丁和图片预览分别使用独立的 `reme apply_patch` 和 `reme view_image`。

## 出错后怎么继续？

- **脚本找不到上次的变量。** 每次 `reme python` 都是新的环境。要复用的代码放进同一段脚本，跨次保留的结果写进文件。
- **输出太长。** 先统计再打印，只展示前几项和出处。要看执行详情，在 `reme python` 后、`<<'PY'` 前加 `cli_json=true`，查 `metadata.reme_python`。
- **内存不够或超时。** 先缩小目录和文件范围，分批处理。上面的详细报告会保存每处来源，只要数量时改用计数器。[默认限制](../../reme/schema/python_execution.py)包括 256 MiB 内存。脚本失败前写入的文件可能仍在，重试前先检查。
