---
name: reme
description: 用 ReMe CLI 查找记忆、读写 remefs:// 文件、批量处理笔记和传输文件。仅提供工具的会话可使用对应的 MCP 工具。
---

# 使用 ReMe

在宿主终端先用 `reme health_check` 和 `reme help` 确认服务和权限。CLI 默认走 HTTP，远端加 `host=… port=…`，令牌只放在 `REME_API_TOKEN` 环境变量里。

```bash
reme shell cmd="cat remefs://project/mailer/meeting.md"
```

只有工具时用已授权的 `reme_shell`，参数为 `{"cmd":"cat remefs://project/mailer/meeting.md"}`。其他 `reme <操作>` 同理，按实际工具名传 JSON。不要在 ReMe Shell 里运行 `reme` 或切换入口绕过权限。

工作区路径统一用 `remefs://`，补丁头也一样。工具返回的路径直接复用。已知路径就读原文，记得字样用 `rg`，按话题或标签用 `search`，跨文件统计用 Python。引用核对过的路径和行号。
在 `file_system` 中，`remefs://project/` 和 `remefs://resource/` 都可读写，项目目录中的 Markdown 会建索引。`default` 还允许读写 `remefs://auto_memory/` 和 `remefs://global/`。每次调用仍受具体授权限制。

仅在需要精确时间或判断是否到期时，运行 `reme shell cmd="date +%FT%T%z"`，或调用已授权的 `reme_shell`，参数为 `{"cmd":"date +%FT%T%z"}`。结果使用应用时区，带 UTC 偏移量。需要 UTC 时用 `date -u +%FT%TZ`。记录历史事件以来源时间为准。

## 常用操作

| CLI 示例 | 用途 |
| --- | --- |
| `reme search query="发布" 'tags=["research"]' limit=5` | 先按标签筛选笔记，再按正文关键词查原文 |
| `reme list_tags path=remefs://project/mailer order_by=file_count order=desc page_size=10` | 不确定标签名时先看哪些标签最常用 |
| `reme traverse path=remefs://project/mailer/meeting.md direction=backward depth=1` | 找出哪些笔记链接到了这份笔记 |
| `reme shell cmd="sed -n '1,3p' remefs://project/mailer/meeting.md"` | 读原文、查目录、搜索和追加 |
| `reme shell cmd="sed -i 's/pending/verified/g' remefs://project/mailer/meeting.md"` | 在可写目录原地替换，默认不输出内容。Context Agent 的 Shell 只读 |
| `reme list_notes path=remefs://project/mailer` | 列出单个目录下 Markdown 笔记的路径、名称和摘要 |
| `reme update_frontmatter path=remefs://project/mailer/meeting.md key=my_key value=my_value` | 新增或替换一个自定义文件头字段，保留正文 |
| `reme apply_patch < changes.patch` | 新建、覆盖、局部修改或删除 UTF-8 文件 |
| `reme view_image path=remefs://project/mailer/board.png detail=high` | 看图片。细节可选 `high` 或 `original` |
| `reme python code="print(reme.head('remefs://project/mailer/meeting.md', n=3).text)"` | 读取前三行，或在脚本里组合多步操作 |
| `reme list_context type=session limit=3` | 从最近活跃的会话中找上次进展 |
| `reme list_context type=global` | 查跨项目通用的用户偏好 |
| `reme list_context type=project project_name=mailer` | 查 mailer 的项目约定和决策 |
| `reme manage_agent action=list_projects` | 查询项目与工作目录的映射 |
| `reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'` | 把来源机器上的工作目录绑定到 mailer |
| `reme manage_agent action=get_task project_name=mailer` | 查看 mailer 的任务全文和来源 |
| `reme manage_agent action=list` | 查看各 Agent 的开关和积压 |
| `reme manage_agent action=get_task agent_name=auto-dream` | 查看生效的完整任务及来源 |
| `reme manage_agent action=reset_task agent_name=auto-dream` | 删除自定义任务，恢复内置默认值 |
| `reme manage_reminder action=list` | 查看当前收件人的待处理提醒 |
| `reme manage_reminder action=list notice_id=NOTICE_ID` | 用返回的 ID 查一条提醒及回执 |
| `reme manage_reminder action=mark_read notice_id=NOTICE_ID` | 处理后记录接收 Agent 已读，送达和用户已读另看回执 |
| `reme help` | 查看可见操作的原名和参数。`cmd:string*` 表示必填字符串，`limit:integer=5` 表示默认值为 5 |
| `reme health_check` | 检查组件启动状态。若返回 `unhealthy`，加 `show_metadata=true` 查找 `is_started=false` 的组件 |
| `reme version` | 查看当前连接的 ReMe 服务版本 |

- 接续任务时优先查 `type=session`，按 `description` 选相关会话，再用 Shell 打开非空的 `origin_path`。已配置项目绑定时可加 `project_name` 筛选会话。
- `search` 的 `limit` 按文件计。传 `query` 查正文，多个词允许部分命中。`context_lines=0` 只看命中行，省略 `page`。可用 `tags` 先筛文件，默认匹配任一标签，要求全部标签用 `tag_match=all`。仅按标签列文件时可用 `page` 翻页，省略 `context_lines`。
- 核对已保存的会话引用时，将引用的 `generation` 作为 Shell 的 `expected_generation` 传入。修改采集的 JSONL 或其元数据可能使引用失效、中断待处理任务。遇到 `index_rebuilding` 时先查原文，用 `reme health_check show_metadata=true` 查看 `index_ready`。
- `refresh_indexes`、`reconcile_indexes`、`watch_codex`、`watch_claude`、`run_auto_memory`、`run_auto_dream`、`run_auto_project` 由服务调度。`read_inbox` 仅供当前任务使用。后台任务只在指定目录写入。
- `*** Add File` 可覆盖已有文件，每行以 `+` 开头。改局部用 `*** Update File`，删文件用 `*** Delete File`。Context Agent 的 Shell 只读，正文用 `apply_patch`，文件头用 `update_frontmatter`。
- 用 `update_frontmatter` 时，先在 Python 中用 `reme.stat(path).version` 取版本，再读笔记，提交时传入 `expected_version`。发生版本冲突后，检查最新笔记，用新版本只重试该字段。`key` 是自定义顶层字段名，`value` 是完整的 JSON 值。数组和对象会整体替换。
- HTTP CLI 保留 Shell 和 Python 的退出码。加 `cli_json=true` 查看完整响应。`execution_timeout` 限制执行秒数，`timeout` 限制客户端等待。失败后先检查 `[Modified]` 或 `changed_paths`，避免重复写入。

查状态或启停整个项目 Agent 传 `agent_name=auto-project`。操作项目任务只传 `project_name`。先读任务，再用 `reme manage_agent action=update_task project_name=mailer < task.md` 提交全文，保存到 `remefs://agents/auto-project/mailer/TASK.md`。

目录用 `paths` 数组。`bind` 追加，`replace` 全量替换，`unbind` 仅移除指定目录并保留任务和笔记。替换前用 `list_projects` 核对已有绑定。工作区权限受限时，`manage_agent` 只允许 `list_projects`。

任务模板决定整条用户消息。保留调用 `reme_read_inbox()` 的要求、目标文件路径 `{path}` 和需要的当前时间 `{current_time}`。

要修改其他 Agent 的任务，先用 `get_task` 读当前 `task`，保留用户没要求变更的部分。用 `reme manage_agent action=update_task agent_name=auto-dream < task.md` 提交改好的完整正文，工具调用将正文传给 `task`。下批生效。`source=default` 跟随内置版本，`source=workspace` 优先读 `remefs://agents/<agent_name>/TASK.md`。仅在用户要求恢复默认时使用 `reset_task`。

## 从 Bash 传入多行文本

省略正文参数，用带引号的 HereDoc 保留缩进和变量。直接调用工具时只传 `patch`、`cmd` 或 `code` 的正文。

```bash
reme shell cmd="mkdir -p remefs://project/mailer"
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/plan.md
+# 计划
+TODO 发布文档
*** End Patch
PATCH

reme shell <<'EOF'
notes=remefs://project/mailer
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
EOF

reme python <<'PY'
for line in reme.iter_lines("remefs://project/mailer/plan.md"):
    if "TODO" in line:
        print(line)
PY

reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mailer/plan.md
@@
-TODO 发布文档
+DONE 发布文档
*** End Patch
PATCH
```

本机文件用物理绝对路径。默认跳过相同内容，明确覆盖时加 `overwrite=true`。工具传输需要本机 `transfer_dir` 授权，网络 `/mcp` 不提供传输。

```bash
reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md
reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"
```

## Shell 命令速查

运行 `reme shell cmd="rg --help"` 看用法、选项和示例，其他命令同理。以下 44 个入口受授权限制。每次调用独立，直接写 `remefs://` 路径，不支持 `cd`、`pwd` 或任意本机程序。
用 `|` 串联、`<` 读入、`>` 覆盖、`>>` 追加。参数可能以短横线开头时用 `--` 分隔。递归搜索用 `rg` 或 `grep -r`，进入隐藏目录用 `rg --hidden`。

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

**哪些项目笔记里写了待办？** 假设 `remefs://project/mailer/meeting.md` 里有三行，另一份 `remefs://project/mailer/sync.md` 也记了第一行。

```text
TODO 小林 核对接口
TODO 小周 更新文档
TODO 小林 补测试
```

用 `rg` 搜索 Markdown 文件中以 `TODO ` 开头的行。`-n` 保留行号，`head` 最多显示 5 条。

```bash
reme shell cmd="rg -n -g '*.md' '^TODO ' remefs://project/mailer | head -n 5"
```

## Python 批处理

在独立 WASI 沙箱里用预置的 `reme` 对象，不能直接访问本机文件或网络。`*` 后传关键字参数，用 `print` 只输出摘要。
短文本用 `.text`，遇到失败或截断会报错。只预览用 `grep`，统计全部用 `iter_grep`。大文件用 `iter_lines`，目录用 `iter_find`。三者自动翻页，`page_size` 控制每批条数上限，仍遵守文件和调用总量限制。

| Python 方法和默认参数 | 用途和返回值 |
| --- | --- |
| `reme.ls(path="remefs://", *, hidden=False)` | 列出当前层的条目，返回列表 |
| `reme.stat(path)` | 查看 `path`、`kind`、`size` 和 `version` |
| `reme.find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False)` | 递归查找，返回条目列表。`kind` 可选 `file` 或 `directory` |
| `reme.grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, limit=100)` | 返回 `matches` 和 `truncated`。每条有 `path`、`line`、`text` |
| `reme.iter_find(path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False, page_size=256)` | 逐项返回目录或文件信息 |
| `reme.iter_grep(pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, page_size=256)` | 逐条返回 `path`、`line`、`text` |
| `reme.iter_lines(path, *, keepends=False, page_size=4096)` | 逐行返回字符串，可保留换行符 |
| `reme.cat(path, *, number=False)` | 读全文。用 `number=True` 显示行号 |
| `reme.head(path, *, n=10)` | 读取前 n 行 |
| `reme.tail(path, *, n=10)` | 读取后 n 行 |
| `reme.sed(script, path=None, *, stdin=None, quiet=False, in_place=False)` | 处理文件或标准输入，二选一。`reme.sed("2,4p", path, quiet=True).text` 取第 2 到 4 行，原文件不变。可写文件用 `reme.sed("s/old/new/", path, in_place=True)` 原地修改 |
| `reme.tee(path, *, stdin, append=False, create_only=False, expected_version=None)` | 写入并回显文本或字节。默认覆盖，可追加、只新建或校验版本 |
| `reme.view_image(path, detail="high")` | 返回图片和尺寸，图片会随工具结果发给模型 |
| `reme.apply_patch(patch)` | 应用补丁，查看 `changed_paths` |
| `reme.read_bytes(path)` | 读原始字节，返回 `bytes` |
| `reme.write_bytes(path, data, *, mode="create", expected_version=None)` | 写入 `bytes`，返回 `changed_paths` 和 `version` |
| `reme.sort(*, stdin, unique=False, reverse=False, numeric=False)` | 对文本或字节按行排序，用 `result.text` 取文本 |
| `reme.mkdir(path, *, parents=False)` | 建目录。`parents=True` 可连同父目录一起建 |
| `reme.touch(path, *, create=True, atime=True, mtime=True)` | 新建空文件或更新时间戳 |
| `reme.cp(src, dst, *, recursive=False, overwrite=False)` | 复制文件。复制目录用 `recursive=True` |
| `reme.mv(src, dst, *, overwrite=False)` | 移动或改名 |
| `reme.rm(path, *, recursive=False)` | 删除文件。删除目录需显式传 `recursive=True` |

**每人有几项待办？同一个人的同一件事只算一次。**

```python
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    _, owner, task = hit.text.strip().split(maxsplit=2)
    tasks.setdefault(owner, set()).add(task)

report = "\n".join(f"{name} {len(items)} 项" for name, items in sorted(tasks.items()))
print(report)
```

“核对接口”记了两次，去重后共 **3 项**，小林 2 项，小周 1 项。用户要求保存时，在同一段代码末尾加上 `reme.tee("remefs://project/mailer/todo.md", stdin=report, create_only=True)`。脚本中途失败时，之前的写入仍可能生效。重试前先核对 `changed_paths` 里的文件。

并发修改时先用 `reme.stat(path).version` 取版本，再读文件，最后用 `reme.tee(path, stdin=text, expected_version=version)` 写回。版本冲突时重新读取。回显截断时文件可能已写完整。
