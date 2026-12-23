# Python CodeAct

两篇笔记里写了三行待办。你想知道哪些任务重复了，又想保留每一处出处。把文字去重很简单，难的是去重以后还知道该去哪里核对。这时候适合让 Python 一边读，一边把每项任务对应的文件和行号记下来。

## 先读一行，看看脚本在哪儿运行

准备好[快速开始的原始笔记](./quick_start.md#notes)。在终端二把下面整段交给 `reme python`。

```bash
reme python <<'PY'
path = "remefs://project/mailer/tue.md"
print(reme.cat(path).text.splitlines()[0])
PY
```

```text
The server accepted mail 42 before the client timed out.
```

[ReMe](../../reme/steps/file_system/execution.py) 会在独立的 Python 环境里运行这段代码。这个环境叫沙箱。里面已经有 `reme` 对象，可以直接用它读写有权限的文件。不要用本机的 `open()` 打开 `remefs://` 路径，也不能依赖电脑上另外安装的包或者网络。

![WASI 中的 reme 对象通过 RemeBridge 在授权范围内访问文件系统](../figure/reme5/files.svg)

## 一次拿两条，会漏掉第三条吗？

```bash
reme python <<'PY'
root = "remefs://project/mailer"
hits = reme.iter_grep("^TODO ", root, glob="*.md", page_size=2)
print(sum(1 for hit in hits))
PY
```

结果是 `3`。`page_size=2` 表示一次最多取两条。循环继续时，[ReMe](../../reme/components/file_system/python/iterators.py)会接着取下一页，所以第三条也算进去了。如果只想看看前两条，可以用 `reme.grep("^TODO ", root, limit=2)`，读它的 `.matches` 和 `.truncated`。

## 跨文件汇总待办

先用[快速开始](./quick_start.md#notes)写入两份笔记。下面的脚本用 `iter_grep` 自动翻页，合并内容相同的待办，按出现次数降序显示前 5 项，每项最多列出 3 处来源。示例输出使用修改前的笔记。

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
tasks = defaultdict(list)
for hit in reme.iter_grep("^TODO ", root, glob="*.md"):
    task = hit.text[5:].strip()
    if task:
        tasks[task].append(hit.path + ":" + str(hit.line))

ranked = sorted(tasks.items(), key=lambda item: (-len(item[1]), item[0]))
lines = ["TODO (" + str(len(tasks)) + ")"]
for task, refs in ranked[:5]:
    lines.append(str(len(refs)) + "x " + task)
    lines.extend("  " + ref for ref in sorted(refs)[:3])
report = "\n".join(lines)
print(report)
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

`TODO (2)` 表示共有两项不同的待办。第一项出现了两次，可以根据路径和行号回到原文。脚本只读取文件。直接调用工具时，将 `from collections` 到 `print(report)` 的代码传给 `code`，保留缩进。

如果要保存结果，在有写权限时将下面一行加到同一段脚本的 `print(report)` 之后。每次调用的变量相互独立。目标文件已存在时，`create_only=True` 会阻止覆盖。

```python
reme.tee(root + "/todos.txt", stdin=report, create_only=True)
```

## 选择读取方式

| 你想做什么 | 用哪个方法 | 返回什么 |
| --- | --- | --- |
| 读完整的小文件 | `reme.cat(path).text` | 一段文字，读取失败或截断时会报错 |
| 看文件有没有变 | `reme.stat(path).version` | 当前版本，保存时可以拿来核对 |
| 找目录里的文件 | `reme.iter_find(root, name="*.md", kind="file")` | 每个文件的信息，用 `.path` 取路径 |
| 一行一行读大文件 | `reme.iter_lines(path)` | 每次一行文字，默认去掉换行符 |
| 找出每处匹配 | `reme.iter_grep(pattern, root)` | 每条都有 `.path`、`.line`、`.text` |

例如，只看还有待办的笔记，可以逐行计数，跳过没有待办的摘要。这样就算笔记很长，也不用一次把全文放进列表。

```bash
reme python <<'PY'
root = "remefs://project/mailer"
counts = {}
for entry in reme.iter_find(root, name="*.md", kind="file"):
    lines = reme.iter_lines(entry.path)
    count = sum(line.startswith("TODO ") for line in lines)
    if count:
        counts[entry.path] = count
for path in sorted(counts):
    print(path, counts[path])
PY
```

```text
remefs://project/mailer/mon.md 1
remefs://project/mailer/tue.md 2
```

## 修改已有文件 {#version}

现在想给周一的笔记加标题。为了保留原来的行号，先复制一份到练习目录。用 [`create_only=True`](../../reme/components/file_system/python/sdk.py) 保护已有文件。写入后要看 `exit_code`，不能只看脚本有没有跑完。

```bash
reme python <<'PY'
source = "remefs://project/mailer/mon.md"
copy = "remefs://project/mon-practice.txt"
result = reme.tee(copy, stdin=reme.cat(source).text, create_only=True)
if result.exit_code:
    raise RuntimeError(result.stderr)
print(reme.cat(copy).text.strip())
PY
```

如果提示文件已经存在，先停下，换个没用过的文件名，两段代码里一起改。确认刚才的副本是自己的，再继续。

```bash
reme python <<'PY'
p = "remefs://project/mon-practice.txt"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Monday"):
    result = reme.tee(p, stdin="# Monday\n\n" + body, expected_version=v)
    if result.exit_code:
        raise RuntimeError(result.stderr)
print(reme.cat(p).text.strip())
PY
```

先记下版本，再读正文。写回时的 `expected_version=v` 表示“只有文件还是刚才那个版本，才写入”。如果有人抢先保存了，重新读一遍，对比两边的改动再决定怎么合并。只为消除报错而去掉版本检查，可能会盖掉别人的修改。

## 出错后怎么继续？

- **脚本找不到上次的变量。** 每次 `reme python` 都是新的环境。要复用的代码放进同一段脚本，跨次保留的结果写进文件。
- **输出太长。** 先统计再打印，只展示前几项和出处。要看执行详情，在 `reme python` 后、`<<'PY'` 前加 `cli_json=true`，查 `metadata.reme_python`。
- **内存不够或超时。** 先缩小目录和文件范围，用迭代器边读边算。上面的详细报告会保存每处来源，只要数量时改用计数器。[默认限制](../../reme/schema/python_execution.py)包括 256 MiB 内存。脚本失败前写入的文件可能仍在，重试前先检查。
