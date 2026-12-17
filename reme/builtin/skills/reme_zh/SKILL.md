---
name: reme
description: 通过 Agent 工具、MCP 或 CLI 使用 ReMe。适用于检索记忆、按标签和链接找笔记、读写 remefs:// 文件、传输本机文件、批量处理内容或检查 ReMe 服务。
---

# 使用 ReMe

## ReMe 文件系统

ReMe 把记忆存成文件，`remefs://` 是工作区根目录。用 `write` 写下的 `remefs://daily/meeting.md`，可以用 `read` 打开、用 Shell 的 `rg` 搜索，也可以用 Python 的 `reme.read()` 读取。它们访问同一份原文。索引可以从原文重建。

| 默认目录 | 内容示例 | 默认文件权限 | 索引范围 |
| --- | --- | --- | --- |
| `remefs://daily/` | 每日记录、会议笔记 | 读写 | Markdown |
| `remefs://digest/` | 总结、提炼出的决定 | 读写 | Markdown |
| `remefs://project/` | 项目资料、工作草稿 | 读写 | 无 |
| `remefs://resource/` | 上传的附件、截图 | 读取、上传、下载 | 无 |

默认使用本地文件，也可配置数据库存储。两种后端都用相同的工作区路径。ReMe 可以运行在远端，不要把 `remefs://` 拼成本机路径。本机文件用宿主工具访问，在本机和工作区之间传文件用 `upload` 和 `download`。

先看手头的线索。**知道路径**就读原文，**只记得话题或标签**就查索引，**知道具体字样**就用 Shell 搜原文。跨文件去重、统计或生成报告用 Python。回答时引用核对过的文件路径和行号。

## 选择入口

- **Agent 工具或 MCP**。从目标工作区的工具列表里选操作，按当前参数定义传 JSON。表中是默认工具名。宿主可能另加服务名或命名空间，直接用会话显示的完整名称。
- **CLI**。在已授权的本机终端执行 `reme <操作> key=value`。把表中 JSON 的每个字段写成一个参数，`{}` 表示无需参数。字符串含空格时加引号，数组用单引号包住 JSON。连接远端时可以追加 `host=… port=…`。
  - 如果服务启用了令牌鉴权，请在运行 CLI 的环境中将 `REME_API_TOKEN` 设为与服务端相同的令牌。CLI 会自动读取，不要把令牌写入命令参数或回复。
- 每次操作只用一个入口。不要换入口绕过权限，写入结果未知时先核对目标文件。下表列出默认能力，实际以会话授权为准。

## 找记忆

默认只索引 `daily` 和 `digest` 里的 `.md` 文件。复核刚写入的内容，或查未索引的文件时，用 `read` 或 `shell`。

| 操作 | 工具 / MCP | CLI | 使用场景 | 参数示例 |
| --- | --- | --- | --- | --- |
| `search` | `reme_search` | `reme search` | 用关键词找段落，用标签筛选文件 | `{"query":"发布","tags":["research"],"limit":5}` |
| `list_tags` | `reme_list_tags` | `reme list_tags` | 不确定标签名时先看哪些标签最常用 | `{"path":"remefs://daily","order_by":"file_count","page_size":10}` |
| `traverse` | `reme_traverse` | `reme traverse` | 找出哪些笔记链接到了这份笔记 | `{"path":"remefs://daily/meeting.md","direction":"backward","depth":1}` |

- `search` 至少传非空 `query` 或 `tags`。用 `path` 缩小范围，`limit` 默认 5。多个标签默认 `tag_match=any`，要求全部命中用 `all`。
  - 有 `query` 时，可加标签筛选。默认按 BM25 排序，返回路径、行号和片段。`context_lines` 默认 2，设为 0 只看命中行。不要传 `page`。
  - 只有 `tags` 时，按路径分页返回文件。`page` 从 1 开始，`limit` 最大 1000。不要传 `context_lines`。
- `list_tags` 统计可见文件。默认 `order_by=tag` 升序，按 `file_count` 默认降序，可显式设置 `order=asc` 或 `desc`。`page` 从 1 开始，`page_size` 默认 100，最大 1000。
- `traverse` 的 `path` 可传一个文件或文件数组。`direction` 用 `forward` 查引用、`backward` 查被引用、默认 `both` 查双向。`depth` 默认 1，0 只看起点。

例如，找研究笔记里的发布决定，再沿链接核对会议记录。用返回的实际路径替换示例路径。标签和链接结果中的相对路径要先补上 `remefs://`。

```bash
reme list_tags order_by=file_count page_size=10
reme search 'tags=["research"]' page=1
reme search query="发布" 'tags=["research"]' context_lines=1
reme traverse path=remefs://daily/release.md direction=forward
reme read path=remefs://daily/meeting.md start_line=1 end_line=12
```

## 阅读和修改文件

| 操作 | 工具 / MCP | CLI | 使用场景 | 参数示例 |
| --- | --- | --- | --- | --- |
| `read` | `reme_read` | `reme read` | 读原文。行号从 1 开始，包含首尾行 | `{"path":"remefs://daily/meeting.md","start_line":1,"end_line":3}` |
| `view_image` | `reme_view_image` | `reme view_image` | 看白板照片或截图 | `{"path":"remefs://resource/board.png","detail":"high"}` |
| `write` | `reme_write` | `reme write` | 新建笔记。追加用 `mode=append`，整篇替换用 `mode=replace` | `{"path":"remefs://digest/summary.md","content":"还有 3 项待办。"}` |
| `edit` | `reme_edit` | `reme edit` | 改一处文字。默认要求原文只出现一次 | `{"path":"remefs://daily/meeting.md","old":"TODO 小林 补测试","new":"DONE 小林 补测试"}` |
| `apply_patch` | `reme_apply_patch` | `reme apply_patch` | 一次改多处或多个文件。补丁头写工作区相对路径 | `{"patch":"*** Begin Patch\n*** Update File: daily/meeting.md\n@@\n-TODO 小周 更新文档\n+DONE 小周 更新文档\n*** End Patch"}` |

`read` 默认从第 1 行开始，不指定 `end_line` 时读到末尾或输出上限。检查 `truncated`，需要时分段读。看图默认 `detail=high`，查看原始细节用 `original`。

`write` 的 `mode` 默认 `create`。`edit` 可用 `count` 指定预期匹配数，或用 `replace_all=true` 全部替换，二者不能同用。基于原文修改时，把 `read` 返回的 `version` 作为 `expected_version` 传给 `write` 或 `edit`。冲突时先重读。修改后按 `changed_paths` 核对结果。

## 搜原文和批量处理

| 操作 | 工具 / MCP | CLI | 使用场景 | 参数示例 |
| --- | --- | --- | --- | --- |
| `shell` | `reme_shell` | `reme shell` | 列目录、找文件、筛选文本 | `{"cmd":"ls remefs://daily"}` |
| `python` | `reme_python` | `reme python` | 把多次文件操作和计算写进一段代码 | `{"code":"print(reme.read('remefs://daily/meeting.md').content)"}` |

`shell` 和 `python` 都可传正数 `execution_timeout` 限制执行秒数。CLI 的 `timeout` 控制客户端等待时间。每次执行独立，命令和代码范例见下文。

## 从 Bash 传入多行文本

用 CLI 时省略正文参数，改用带引号的 HereDoc。Bash 会保留 `$f` 和引号，交给 ReMe 处理。结束标记要单独顶格写。直接调用工具或 MCP 时，把正文作为字符串传入 `content`、`cmd`、`code` 或 `patch`，省去外层 CLI 命令和 HereDoc 标记。

```bash
reme write path=remefs://daily/plan.md <<'NOTE'
# 计划
TODO 发布文档
NOTE

reme shell <<'EOF'
for f in remefs://daily/*.md; do
    rg 'TODO' "$f" | head -5
done
EOF

reme python <<'PY'
for line in reme.read("remefs://daily/plan.md").content.splitlines():
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: daily/plan.md
@@
-TODO 发布文档
+DONE 发布文档
*** End Patch
PATCH
```

显式传入正文参数时不读标准输入。标准输入保留空格和末尾换行，零字节输入会报错。需要写入空文件时显式传 `content=''`。只把可信程序交给 `shell` 和 `python`。

## 在本机和工作区之间传文件

| 操作 | 工具 / MCP | CLI | 使用场景 | 参数示例 |
| --- | --- | --- | --- | --- |
| `upload` | `reme_upload` | `reme upload` | 从本机上传文件或目录 | `{"local_path":"/work/share/plan.md","remefs_path":"remefs://resource/plan.md"}` |
| `download` | `reme_download` | `reme download` | 下载文件或目录到本机 | `{"remefs_path":"remefs://resource/plan.md","local_path":"/work/share/copy.md"}` |

`local_path` 是 Agent 所在机器的绝对路径，`remefs_path` 是工作区完整地址。工具只访问授权的 `transfer_dir`。直连网络 `/mcp` 时没有这两个工具。需要传输时使用已授权的本地 stdio 接入或 CLI。文件和目录用法相同。相同内容会跳过，只有明确要覆盖时才传 `overwrite=true`。检查复制和跳过的文件数。

```bash
reme upload local_path="$PWD/plan.md" remefs_path=remefs://resource/plan.md
reme download remefs_path=remefs://resource/plan.md local_path="$PWD/copy.md"
```

## 检查服务与索引

| 操作 | 工具 / MCP | CLI | 使用场景 | 参数示例 |
| --- | --- | --- | --- | --- |
| `help` | `reme_help` | `reme help` | 查看可见操作和参数提示。返回的是原始操作名 | `{}` |
| `health_check` | `reme_health_check` | `reme health_check` | 检查服务是否健康 | `{}` |
| `version` | `reme_version` | `reme version` | 查看当前连接的 ReMe 服务版本 | `{}` |

默认配置 `default.yaml` 用 `reme start config=default` 启动，HTTP 地址为 `http://127.0.0.1:2333`，MCP 挂在 `/mcp`。默认工作区是 `.reme`，`file_system.default` 使用可写的本地存储 `storage.local`，根路径为 `.`。`storage_dir` 和 `index_dir` 分别为 `storage` 和 `indexes`。操作文件始终使用逻辑地址。

服务返回 `healthy` 时索引仍可能在重建。遇到 `index_rebuilding` 时，运行 `reme health_check show_metadata=true`，查看返回的元数据中 `health.components` 下各索引的 `index_ready`，也可先用 Shell 查原文。

| 索引 | 依据 |
| --- | --- |
| `keyword_index` | BM25 检索 Markdown 正文 |
| `tag_index` | 本地索引读取 Markdown 文件头的 `memory_tags: [research]`，每个文件最多 3 个标签，每个最长 64 字符 |
| `file_graph` | 从 Markdown 内联链接、引用式链接和 WikiLink 建立双向查询关系。`[[b]]` 优先找同目录的 `b.md`，再找可读索引中唯一的同名文件。重名时写完整路径，如 `[[daily/b.md]]` |

内部任务 `refresh_indexes` 合并 0.25 秒内通过 ReMe 写入的变更后刷新，并每 30 秒处理积压队列。`reconcile_indexes` 在启动时和每天凌晨 3 点按应用时区核对外部变更。两个任务依次运行，默认不对外开放。

## 用 Shell 像在 Linux 里一样查文件

用 `rg` 或 `grep -r` 递归搜索可见文本，`reme.grep()` 也默认搜索各种文本文件。只查笔记时传 `-g '*.md'` 或 `glob="*.md"`。多个 `-g` 按顺序生效，最后一条匹配规则优先。用 `-g` 明确包含的文件可以是隐藏文件。要进入隐藏目录，加 `--hidden`。`rg -c` 默认省略零匹配项，加 `--include-zero` 可显示它们。

`rg --files remefs://project/{src,tests} | rg 'base.py' | head -5` 列出两个目录里的文件，再从文件名中筛选前五个匹配项。管道中的 `rg` 没有显式路径时读取上游，空输入不会触发目录搜索。用 `rg --help` 查看可用参数。

`shell` 内置以下 44 个命令入口，搜索、排序等由 Rust 原生引擎执行。只支持部分 Linux 参数，实际可用命令受当前授权限制。每次调用独立，直接写 `remefs://` 路径，不支持 `cd`、`pwd` 或任意本机程序。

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

用工具调用时，将命令放在 `cmd` 中。`rg` 只搜 Markdown 文件里以 `TODO ` 开头的行，`-n` 保留行号，`head` 最多显示 5 条。

```json
{"cmd":"rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"}
```

用 CLI 执行同一条命令。

```bash
reme shell cmd="rg -n -g '*.md' '^TODO ' remefs://daily | head -n 5"
```

这里会找到 **4 行**。其中一行是 `remefs://daily/meeting.md:2:TODO 小周 更新文档`。中间的 `2` 是行号。想知道前后还说了什么，就用表里的 `read` 读第 1 到 3 行。

## 用 Python 沙箱串起多步操作（CodeAct）

如果要对比两份清单找遗漏，或把多篇日报合成一份统计表，用 **CodeAct**。做法是让 Agent 写一小段 Python，在一次工具调用里查文件、按规则处理、返回结果。中间数据留在沙箱里，模型只需看最后的输出。

把代码传给 `python` 的 `code` 参数，用 `print` 输出结果。CLI 示例为 `reme python code="print(reme.ls('remefs://daily'))"`。每次调用使用独立的 WASI 沙箱，无法直接访问本机文件和网络。Shell 的 `python -c` 也在沙箱里运行。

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

- **逐条处理搜索结果**用 `reme.grep()`。它走 `rg` 的搜索逻辑，默认最多返回 100 条，统计前先查 `truncated`。需要 `rg`、`grep` 的命令行参数或管道时，用 `shell`。
- **复制或移动文件**默认保留已有目标。当前 `reme.cp()` 和 `reme.mv()` 传 `overwrite=True` 会报错。确需覆盖时，在 `shell` 中用 `cp --overwrite` 或 `mv --overwrite`。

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
