---
name: reme-cli
description: 找回跨会话上下文，管理 ReMe 笔记、文件和提醒。
---

# 用 ReMe 接续工作

只读当前任务需要的内容。已知路径时直接读文件，接续会话或项目时用 `list_context`，按关键词或标签找笔记时用 `search`。

## 1. 连接 ReMe

首次使用或连接失败时先检查服务状态。默认地址是 `127.0.0.1:2333`。连接其他服务时，传入 `--url` 或设置 `REME_URL`。服务开启认证时设置环境变量 `REME_TOKEN`。

```bash
reme health_check
reme health_check --url http://127.0.0.1:2444 --json
```

查看 JSON 中的 `answer.ready`。服务就绪时，索引仍可能在重建。用 `reme help` 查看可用 Job，`reme help name=python` 或 `reme help name=shell` 展开单个 Job 的方法、参数和示例，`reme version` 查看服务端版本。需要启动本地文件服务时，在另一个终端运行 `reme start config=file_system`。采集会话和管理提醒需要完整服务。

普通输出方便阅读和使用管道。需要检查 `success`、`answer` 或 `metadata` 时，普通 Job 可传 `--json`。Shell 和 Python 还要查看 `metadata.reme_shell` 或 `metadata.reme_python` 中的 `exit_code`、`timed_out`、`truncated` 和 `changed_paths`。使用 `--json` 时，CLI 退出码 1 表示 Job 失败。命令本身的退出码要从元数据里读取。`rg` 的命令退出码为 1 表示没有匹配。写入失败或部分完成时，先核对受影响的文件，再决定如何重试。

## 2. 用 list_context 找回上下文

优先选择相关类别。不传参数会返回四组记忆，各组独立分页。仅列有权查看且 `SUMMARY.md` 正文非空的目录。会话按摘要最近更新时间排序。

```bash
reme list_context type=global
reme list_context type=session limit=5
reme list_context harness=codex session_id=mail-42
reme list_context type=project project_name=mailer
reme list_context type=plugin agent_name=auto-finance
```

例子中的 `session.items` 有这样一条记录。

```json
{
  "harness": "codex",
  "session_id": "mail-42",
  "summary": "自动重试复用请求编号。重启后的去重效果还没验证。",
  "path": "remefs://session/codex/mail-42"
}
```

`summary` 就是 `SUMMARY.md` 正文。需要细节时，把 `path` 传给 `list_frontmatter`，按文件名、描述和标签选择相关主题。用 `page=2` 翻页，`group_by=harness` 按来源统计会话数量。

| 目录 | 内容 |
| --- | --- |
| `remefs://session/` | 按来源和会话 ID 整理的摘要与主题 |
| `remefs://plugin/` | 按插件 Agent 名整理的记忆 |
| `remefs://global/` | 偏好和个人信息 |
| `remefs://project/` | 项目笔记、约定和资料 |
| `remefs://resource/` | 采集的会话原文和附件 |

## 3. 查找和阅读笔记

把示例路径换成返回的 `remefs://` 路径。`list_frontmatter` 支持单个 Markdown 文件或目录，返回 `filename`、`path` 和 `frontmatter`。用 Shell 读取相关笔记正文。

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
reme shell cmd="cat remefs://project/mailer/tue.md"
reme shell cmd="nl -ba remefs://project/mailer/tue.md"
```

用有辨识度的错误码、函数名或短语查已索引的 Markdown。多个词可能只命中一部分，用路径或标签缩小范围。`tags` 参数默认检索笔记 YAML 文件头中的 `memory_tags` 字段。

```bash
reme search query="timeout" limit=5
reme search path=remefs://project/mailer 'tags=["mail","retry"]' query="mail accepted" context_lines=1
reme search path=remefs://project/mailer 'tags=["retry"]' page=1
```

`limit` 按文件计数，`context_lines` 指定命中前后各保留几行。标签默认匹配任一项，`tag_match=all` 要求全部匹配。仅按标签查询时可翻页至 `total_pages`。按返回的路径和行号用 Shell 的 `sed -n` 核对原文。

| 场景 | 命令 |
| --- | --- |
| 常用标签 | `reme list_tags path=remefs://project/mailer order_by=file_count order=desc` |
| 查找引用此文件的笔记 | `reme traverse path=remefs://project/mailer/plan.md direction=backward depth=1`（查出链用 `direction=forward`） |

检索和上下文索引异步更新。结果为空时，可能是文件变化尚未进入索引。先直接读已知文件，或用 `rg` 查精确文本、正则、近期修改及未索引的文件。关键词查询传 `--json` 可查看 `metadata.counts.returned`。查不到标签时用 `list_frontmatter` 核对。等待索引刷新或重建就绪后再检索。

按笔记中的 `resource_path` 和 `ranges` 用 Shell 的 `sed -n` 查阅当前文件。行号可能已变化。引用原话前请核实来源，无权访问或无法核实时说明情况。

## 4. 写入和管理笔记

先读已有记录。长期偏好按适用范围保存，项目决定放在对应项目。需要检索的笔记在 YAML 文件头中写简短的 `description` 和 `memory_tags` 数组。笔记之间用相对 Markdown 链接。

`Add File` 和改到新路径的 `Move to` 要求目标不存在。`Update File` 要匹配原文。

```bash
reme shell cmd="test -e remefs://project/mailer/retry.md && echo exists || echo absent"
```

返回 `absent` 时，创建笔记并更新关联记录。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/retry.md
+---
+description: 重启后的邮件去重验证
+memory_tags: [mail, retry]
+---
+# 重试验证
+TODO test retry with the same message ID
*** Update File: remefs://project/mailer/tue.md
@@
 TODO trace message 42
-TODO test retry with the same message ID
+见[重试验证](retry.md)。
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mailer/retry.md"
```

用 `@@` 开始修改块。行首空格保留原文，`-` 删除，`+` 新增（包括空行）。标记后保留原有缩进。删除已核实的草稿时，在补丁起止标记之间写 `*** Delete File: remefs://project/mailer/draft.md`。已有本地补丁可用 `reme apply_patch < changes.patch` 提交。修改按顺序执行，失败不回滚。

用 `update_frontmatter` 修改单个文件头字段。标签传入完整的新 JSON 数组，修改后核对文件头。

```bash
reme update_frontmatter path=remefs://project/mailer/retry.md key=memory_tags 'value=["mail","retry","restart"]'
reme update_frontmatter path=remefs://project/mailer/retry.md key=stage value=review
reme list_frontmatter path=remefs://project/mailer/retry.md
```

### 文件传输

```bash
reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md
reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"
```

本机文件用物理绝对路径。检查传输回执中的 `files_copied` 和 `files_skipped`，已存在的目标可能被跳过。确认覆盖才传 `overwrite=true`。需要查看图片时，先下载到本机，再用 Agent 自带的图片查看工具打开。

## 5. 用 Shell 和 Python 处理复杂任务

每次 Shell 调用从 ReMeFS 根目录开始。把管道和重定向符写在 `cmd` 的引号内，让 ReMe 执行。用 `reme shell cmd="rg --help"` 查 Linux 命令选项。

```bash
reme shell cmd="rg -n 'message 42' remefs://project/mailer | head -n 5"
reme shell cmd="sed -n '1,5p' < remefs://project/mailer/tue.md"
```

| 场景 | 命令 |
| --- | --- |
| 查找和查看 | `ls`、`tree`、`find`、`stat`、`du`。`stat -c '%s %Y %n' FILE` 显示字节数、修改时间（秒）和路径 |
| 读取和比较 | `cat`、`head`、`tail`、`sed`、`nl`、`diff` |
| 搜索 | `rg` 递归查目录，`rg -o` 提取匹配片段，`grep` 查单文件 |
| 检查字节和换行 | `od -c`、`xxd`、`base64` |
| 提取和统计 | `awk`、`cut`、`jq`、`wc`、`sort`、`uniq`，`jq -s` 汇总多个 JSON 值 |
| 管理可写文件 | `mkdir`、`cp`、`mv`、`rm` |

`&&` 成功后继续，`||` 失败后继续。在管道末尾或 `done`、`fi` 后用 `>` 覆盖、`>>` 追加。用 `set -C` 让本次调用的 `>` 只新建，`set +C` 恢复默认行为。`cp` 和 `mv` 默认覆盖普通文件。路径末尾的 `/` 表示目录。`<<'SH'` 的引号让 ReMe 展开变量。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
out="$dir/todo-preview.txt"
if test -e "$out"; then
  echo "文件已存在 $out"
else
  set -C && rg -n -g '*.md' '^TODO ' "$dir" | head -n 10 > "$out"
fi
SH
```

显式指定 `rg -g '*.md'` 时可能匹配隐藏文件。用 `-g '!**/.*'` 排除，Python 里传 `"-g", "!**/.*"`。`jq '."503"'` 读取数字键，`jq -s 'length'` 统计 JSONL 中的 JSON 值数量。

Python Job 已启用且 Shell 允许时，也可在 Shell 中调用 `python` 和 `python3`。以下示例使用预置 `reme` 的 WASI 沙箱。如果 ReMe 提示在宿主机执行，只运行可信代码。`-c` 接收代码，管道传数据。多行脚本可用 `python3 - <<'PY'` 开始，`PY` 单独一行结束。中间数据按管道预算处理，最终展示受显示预算限制。

```bash
reme shell <<'SH'
rg -o 'message [0-9]+' remefs://project/mailer | python -c 'import sys; from collections import Counter; print(Counter(line.strip() for line in sys.stdin))'
SH
```

### Python 命令速查

在 WASI 沙箱中使用预置的 `reme` 对象。每个方法执行一条同名 ReMe Shell 命令。Shell 和 Python 共用命令白名单，各自的步骤可进一步限制可用命令。用 `print(sorted(vars(reme)))` 查看当前脚本可用的方法。参数逐个传入字符串，包括选项和数字。用 `stdin=` 传文本或字节。管道和路径展开等语法交给 `reme shell`。用 `reme help name=python` 查看示例，给命令传 `--help` 查看选项。

| 场景 | 命令 |
| --- | --- |
| 列目录和找文件 | `reme.ls(path).splitlines()`、`reme.find(root, "-type", "f", "-name", "*.md")` |
| 读取文本 | `reme.cat(path).splitlines()`、`reme.head("-n", "1", path).rstrip()` |
| 搜索 | `reme.grep("-n", pattern, path)`、`reme.rg("-g", "*.md", pattern, root)` |
| 查看大小 | `reme.stat("-c", "%s", path)` 返回字节数 |
| 覆盖或追加 | `reme.tee(path, stdin=text)` 覆盖，`reme.tee("-a", path, stdin=text)` 追加。只新建用外层 Shell 的 `set -C` 和 `>` |

单文件 `grep -c` 零匹配时输出 `0`，退出码为 `1`。只有 `(result.error or {}).get('code') == 'not_found'` 表示文件缺失。命令直接返回标准输出字符串，用 `result.splitlines()` 分行。先在原始返回值上检查 `result.exit_code`、`result.stderr` 和 `result.truncated`。命令返回非零不会自动抛出异常。grep 和 rg 返回 1 表示没有匹配。普通 tee 默认覆盖，写后核对退出码和 `changed_paths`。处理大量数据时可用 `grep -c` 直接计数，或在管道预算内接入 `python -c`。

查找多份笔记提到的同一项待办。`rg -0` 用空字符分隔路径与正文。把路径放入集合，同一篇笔记中重复出现的待办只算一次。

```bash
reme python <<'PY'
from collections import defaultdict

root = "remefs://project/mailer"
hits = reme.rg("-0", "-g", "*.md", "^TODO ", root)
if hits.exit_code not in (0, 1) or hits.truncated:
    raise RuntimeError(hits.stderr or "Incomplete search")

notes = defaultdict(set)
for row in hits.splitlines():
    path, task = row.split("\0", 1)
    notes[task.strip()].add(path)

for task, paths in sorted(notes.items()):
    if len(paths) > 1:
        print(task, *sorted(paths), sep="\n  ")
PY
```

## 6. 获取和处理提醒

以接收方身份运行 `reme reminder_inbox action=list` 获取待处理提醒，紧急事项在前。查询不改变状态。

| 目标 | 在 `reme reminder_inbox` 后追加 |
| --- | --- |
| 查看已处理或全部提醒 | `action=list status=read` 或 `action=list status=all` |
| 查看回执 | `action=list notice_id=NOTICE_ID` |
| 标记为已处理 | `action=mark_read notice_id=NOTICE_ID` |

使用各条提醒返回的 `notice_id`。合并相关进展，保留需用户决定的事项。尚未核实或未送达的提醒保持待处理。`read` 表示 Agent 已处理，用户是否已读看 `user_read_at`。

## 7. 管理 Context Agent

用 `reme manage_agent action=list` 查看哪些 Agent 已启用、正在运行或有待处理输入。

| 目标 | 在 `reme manage_agent` 后追加 |
| --- | --- |
| 启用并继续处理积压输入 | `action=enable agent_name=auto-dream` |
| 停用并取消当前运行 | `action=disable agent_name=auto-dream` |
| 查看生效的任务及来源 | `action=get_task agent_name=auto-dream` |
| 替换整个模板 | `action=update_task agent_name=auto-dream < task.md` |
| 恢复内置任务 | `action=reset_task agent_name=auto-dream` |

绑定项目时，`paths` 填来源机器上的绝对工作目录。先用 `reme manage_project action=list project_name=mailer` 确认目录已绑定，再用 `reme manage_project action=get_task project_name=mailer` 读取项目模板。也可用 `update_task` 或 `reset_task`。修改前先读原模板。可选的 `TASK.md` 完整替换默认任务，可用 `{memory_dir}` 和 `{path}` 引用目录和摘要。

| 目标 | 在 `reme manage_project` 后追加 |
| --- | --- |
| 查看绑定 | `action=list` |
| 追加目录，首次绑定时创建项目 | `action=bind project_name=mailer 'paths=["/work/mailer"]'` |
| 替换全部绑定 | `action=replace project_name=mailer 'paths=["/work/mailer","/work/review"]'` |
| 解除指定绑定 | `action=unbind project_name=mailer 'paths=["/work/review"]'` |
