# Python CodeAct

用 Shell 找一行原文，用 Python 处理跨文件的逻辑。`reme python` 在独立 WASI 沙箱执行，预置的 `reme` 对象提供授权文件操作。不要依赖宿主机的 Python 包、网络和本地路径。

![Shell 和 Python 共用授权文件路径](../figure/reme5/files.svg)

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

- 预览匹配用 `reme.grep(pattern, path, limit=10)`。从 `.matches` 取结果，若 `.truncated` 为真，统计时改用 `reme.iter_grep`。
- 遍历目录用 `reme.iter_find(path, name="*.md", kind="file")`，逐行处理大文件用 `reme.iter_lines(path)`。它们和 `iter_grep` 都支持 `page_size`，每次调用仍有资源上限。
- 小文件用 `reme.cat(path).text`。读取失败或输出截断时，`.text` 会报错。完整方法及参数见[内置 Skill](./reference/skills.md)。

## 修改已有文件

下面的命令会给周一的示例笔记添加标题，正文行号会变化。

```bash
reme python <<'PY'
p = "remefs://project/mailer/mon.md"
v = reme.stat(p).version
body = reme.cat(p).text
if not body.startswith("# Monday"):
    reme.tee(p, stdin="# Monday\n\n" + body, expected_version=v)
PY
```

版本冲突表示读取期间有其他写入。请重新读取，确认差异后再提交。脚本中断时，之前的写入可能已生效，重试前先检查结果。
