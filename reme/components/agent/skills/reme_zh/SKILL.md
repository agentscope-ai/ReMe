---
name: reme
description: 查找、阅读或修改 ReMe 工作区里的笔记、图片和项目文件。遇到 remefs:// 地址、跨文件检索、去重统计或批量整理时使用。支持 Linux 风格的 Shell 和 Python 沙箱（CodeAct），可通过 Agent 工具、MCP 或 CLI 调用。
---

# 使用 ReMe

**读一篇笔记、改一处文字**，直接用文件工具。**找出符合条件的文件或行**，用 Shell。**按规则合并、去重、统计**，用 Python。

`remefs://` 是 ReMe 工作区的根。默认可读写 `daily`、`digest`、`project`，`resource` 只读。以当前工具的授权为准。

## 7 个文件工具

| 工具 | 什么时候用 | 调用参数示例（各行独立） |
| --- | --- | --- |
| `reme_read` | 读原文。行号从 1 开始，包含首尾行 | `{"path":"remefs://daily/meeting.md","start_line":1,"end_line":3}` |
| `reme_view_image` | 看白板照片或截图 | `{"path":"remefs://resource/board.png"}` |
| `reme_write` | 默认新建。追加用 `append`，整篇替换用 `replace` | `{"path":"remefs://digest/summary.md","content":"还有 3 项待办。"}` |
| `reme_edit` | 改一处文字。默认要求原文只出现一次 | `{"path":"remefs://daily/meeting.md","old":"TODO 小林 补测试","new":"DONE 小林 补测试"}` |
| `reme_apply_patch` | 一次改多处或多个文件。补丁头写工作区相对路径 | `{"patch":"*** Begin Patch\n*** Update File: daily/meeting.md\n@@\n-TODO 小周 更新文档\n+DONE 小周 更新文档\n*** End Patch"}` |
| `reme_shell` | 列目录、找文件、筛选文本 | `{"cmd":"ls remefs://daily"}` |
| `reme_python` | 把多次文件操作和计算写进一段代码 | `{"code":"print(reme.read('remefs://daily/meeting.md').content)"}` |

根据原文修改时，把 `reme_read` 返回的 `version` 作为 `expected_version` 传给 `reme_edit` 或 `reme_write`。遇到冲突先重读，改完再读回核对。

## 用 Shell 像在 Linux 里一样查文件

用 `rg` 或 `grep -r` 递归搜索可见文本，`reme.grep()` 也默认搜索各种文本文件。只查笔记时传 `-g '*.md'` 或 `glob="*.md"`。多个 `-g` 按顺序生效，最后一条匹配规则优先。用 `-g` 明确包含的文件可以是隐藏文件。要进入隐藏目录，加 `--hidden`。`rg -c` 默认省略零匹配项，加 `--include-zero` 可显示它们。

`rg --files remefs://project/{src,tests} | rg 'base.py' | head -5` 列出两个目录里的文件，再从文件名中筛选前五个匹配项。管道中的 `rg` 没有显式路径时读取上游，空输入不会触发目录搜索。用 `rg --help` 查看可用参数。

`reme_shell` 内置以下 44 个命令入口，搜索、排序等由 Rust 原生引擎执行。只支持部分 Linux 参数，实际可用命令受当前授权限制。每次调用独立，直接写 `remefs://` 路径，不支持 `cd`、`pwd` 或任意本机程序。

| 想做什么 | 可用命令 |
| --- | --- |
| 浏览目录、查文件和大小 | `ls` `tree` `find` `stat` `du` |
| 取文件名或父目录 | `basename` `dirname` |
| 创建、复制、移动、删除 | `mkdir` `rmdir` `touch` `cp` `mv` `rm` |
| 看原文、行号和差异 | `cat` `head` `tail` `nl` `diff` |
| 搜原文、统计、排序去重 | `rg` `grep` `wc` `sort` `uniq` |
| 拆列、拼列、比较有序清单 | `cut` `paste` `comm` |
| 转换文本、处理字段和 JSON | `tr` `sed` `awk` `jq` |
| 输出、生成序列、另存一份 | `echo` `printf` `seq` `tee` |
| 编码、查看十六进制、校验 | `base64` `xxd` `md5sum` `sha256sum` |
| 判断条件、分批传参 | `test` `[ ... ]` `xargs` |
| 查看时间、等待 | `date` `sleep` |
| 在沙箱里执行 Python | `python -c` |

用 `|` 串联命令，`<` 读入文件，`>` 覆盖写入，`>>` 追加。用 `&&`、`||` 按执行结果决定下一步。循环支持 `for … in …; do …; done`、`break` 和 `continue`。

在循环里用 `if …; then …; else …; fi` 筛选，可把 `done` 后的输出接入管道。`d=$(ls -td remefs://project/tmp/*/ | head -1)` 将结果存为本次调用的一个值，用 `"$d/service.log"` 引用。用 `<<'EOF'` 输入多行原文，以单独一行 `EOF` 结束。`2>/dev/null` 只丢弃本条命令的错误输出，保留原写法。

变量或 `xargs` 的输入可能以 `-` 开头时，在目标命令的参数前加 `--`，例如 `echo -- "$value"` 或 `xargs -I{} echo -- {}`。

**哪些日报里写了待办？** 假设 `remefs://daily/meeting.md` 里有三行，另一份 `remefs://daily/sync.md` 也记了第一行。

```text
TODO 小林 核对接口
TODO 小周 更新文档
TODO 小林 补测试
```

把下面的参数传给 `reme_shell`。`rg` 只搜 Markdown 文件里以 `TODO ` 开头的行，`-n` 保留行号，`head` 最多显示 5 条。

```json
{"cmd":"rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"}
```

这里会找到 **4 行**。其中一行是 `remefs://daily/meeting.md:2:TODO 小周 更新文档`。中间的 `2` 是行号。想知道前后还说了什么，就用表里的 `reme_read` 读第 1 到 3 行。

只知道主题时，可另行调用 `search` 查已索引的笔记。按标签或链接查找时，用 `list_tags` 或 `traverse`。这三个是独立的 ReMe 工具，直接调用即可。

## 用 Python 沙箱串起多步操作（CodeAct）

如果要对比两份清单找遗漏，或把多篇日报合成一份统计表，用 **CodeAct**。做法是让 Agent 写一小段 Python，在一次工具调用里查文件、按规则处理、返回结果。中间数据留在沙箱里，模型只需看最后的输出。

把代码传给 `reme_python` 的 `code` 参数，用 `print` 输出结果。每次调用使用独立的 WASI 沙箱，无法直接访问本机文件和网络。Shell 的 `python -c` 也在沙箱里运行。

沙箱已提供 `reme` 对象，直接用下面 17 个方法。`path`、`src`、`dst` 都用 `remefs://` 地址。`*` 后面的参数要写参数名。操作范围以当前授权为准。

| Python 方法和默认参数 | 用途和返回值 |
| --- | --- |
| `reme.ls(path="remefs://", *, hidden=False)` | 列出当前层的条目，返回列表 |
| `reme.stat(path)` | 查看单个条目的 `path`、`kind`、`size` 等 |
| `reme.find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False)` | 递归查找，返回条目列表。`kind` 可选 `file` 或 `directory` |
| `reme.grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, limit=100)` | 返回 `matches` 和 `truncated`。每条有 `path`、`line`、`text` |
| `reme.read(path, start_line=1, end_line=None)` | 读文本，取 `content`、`version` 和 `truncated` |
| `reme.view_image(path, detail="high")` | 返回图片和尺寸，图片会随工具结果发给模型 |
| `reme.write(path, content, mode="create", expected_version=None)` | 写文本，返回 `changed_paths` 和 `version` |
| `reme.edit(path, old, new, replace_all=False, count=None, expected_version=None)` | 替换原文。`count` 指预期匹配次数，与 `replace_all=True` 互斥 |
| `reme.apply_patch(patch)` | 应用补丁，查看 `changed_paths` |
| `reme.read_bytes(path)` | 读原始字节，返回 `bytes` |
| `reme.write_bytes(path, data, *, mode="create", expected_version=None)` | 写入 `bytes`，返回 `changed_paths` 和 `version` |
| `reme.sort(*, stdin, unique=False, reverse=False, numeric=False)` | 对文本或字节按行排序，用 `result.stdout.decode()` 取文本 |
| `reme.mkdir(path, *, parents=False)` | 建目录。`parents=True` 可连同父目录一起建 |
| `reme.touch(path, *, create=True, atime=True, mtime=True)` | 新建空文件或更新时间戳 |
| `reme.cp(src, dst, *, recursive=False, overwrite=False)` | 复制文件。复制目录用 `recursive=True` |
| `reme.mv(src, dst, *, overwrite=False)` | 移动或改名 |
| `reme.rm(path, *, recursive=False)` | 删除文件。删除目录需显式传 `recursive=True` |

- **逐条处理搜索结果**用 `reme.grep()`。它走 `rg` 的搜索逻辑，默认最多返回 100 条，统计前先查 `truncated`。需要 `rg`、`grep` 的命令行参数或管道时，用 `reme_shell`。
- **复制或移动文件**默认保留已有目标。当前 `reme.cp()` 和 `reme.mv()` 传 `overwrite=True` 会报错。确需覆盖时，在 `reme_shell` 中用 `cp --overwrite` 或 `mv --overwrite`。

**每人有几项待办？同一个人的同一件事只算一次。** 统计时重新查询，避免漏掉预览范围外的记录。每行按「状态 负责人 任务」拆开，给每个人建一个集合，重复的任务放进去也只算一次。

```python
hits = reme.grep("^TODO ", "remefs://daily", glob="*.md")
if hits.truncated:
    raise ValueError("结果有截断，请分批查询后合并去重")

tasks = {}
for hit in hits.matches:
    _, owner, task = hit.text.strip().split(maxsplit=2)
    tasks.setdefault(owner, set()).add(task)

report = "\n".join(f"{name} {len(items)} 项" for name, items in sorted(tasks.items()))
print(report)
```

“核对接口”记了两次，去重后共 **3 项**，小林 2 项，小周 1 项。用户要求保存时，在同一段代码末尾加上 `reme.write("remefs://digest/todo.md", report)`。脚本中途失败时，之前的写入仍可能生效。重试前先核对 `changed_paths` 里的文件。

## 通过 Agent、MCP 或 CLI 调用

Agent 已有工具时，直接传表里的 JSON。外部 Agent 可连接默认 MCP 地址 `http://127.0.0.1:2333/mcp`。使用 CLI 时，在一个终端运行 `reme start config=default`，再在另一个终端查看帮助、运行同一条查询。

```bash
reme help
reme reme_shell cmd="rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"
```

在本机和工作区之间传文件，用 `reme upload` 或 `reme download`。`local_path` 填本机绝对路径，`remefs_path` 填虚拟地址。
