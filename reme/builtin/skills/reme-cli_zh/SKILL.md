---
name: reme-cli
description: 找回跨会话上下文，管理 ReMe 笔记、文件和提醒。
---

# 用 ReMe 接续工作

只读当前任务需要的内容。已知路径时直接读文件，只有关键词时用 `reme search`。

## 1. 用 list_context 找回上下文

不传参数可查看全局、会话、项目和插件四组记忆。只列有权查看且摘要非空的目录。会话按摘要最近更新时间排序。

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

`summary` 就是 `SUMMARY.md` 正文。需要细节时，把 `path` 传给 `list_frontmatter`，按文件名、描述和标签选择主题。

```bash
reme list_frontmatter path=remefs://session/codex/mail-42
```

各组独立分页，使用 `page=2` 翻页。`reme list_context group_by=harness` 按来源统计会话，返回 `harness` 和 `session_count`。`project_name` 只用于项目，`agent_name` 只用于插件。

## 2. 在 ReMeFS 中处理文件

把示例路径换成返回的 `remefs://` 路径。仅启用 `file_system` 预设时，在已授权的项目和资源目录内操作。

| 目录 | 内容 |
| --- | --- |
| `remefs://session/` | 按来源和会话 ID 整理的摘要与主题 |
| `remefs://plugin/` | 按插件 Agent 名整理的记忆 |
| `remefs://global/` | 偏好和个人信息 |
| `remefs://project/` | 项目笔记、约定和资料 |
| `remefs://resource/` | 采集的会话原文和附件 |

### 用 Shell 操作文件

每次从 ReMeFS 根目录开始。把管道和重定向符写在 `cmd` 的引号内，让 ReMe 执行。用 `reme shell cmd="rg --help"` 查 Linux 命令选项。

```bash
reme shell cmd="rg -n 'message 42' remefs://project/mailer | head -n 5"
reme shell cmd="sed -n '1,5p' < remefs://project/mailer/tue.md"
```

| 场景 | 命令 |
| --- | --- |
| 定位和查看属性 | `ls`、`tree`、`find`、`stat`、`du` |
| 读取和比较 | `cat`、`head`、`tail`、`sed`、`nl`、`diff` |
| 搜索 | `rg` 递归查目录，`grep` 查单文件 |
| 提取和统计 | `awk`、`cut`、`jq`、`wc`、`sort`、`uniq` |
| 管理可写文件 | `mkdir`、`cp`、`mv`、`rm` |

`&&` 成功后继续，`||` 失败后继续。管道末尾用 `>` 覆盖，`>>` 追加。`<<'SH'` 的引号让 ReMe 展开变量。

```bash
reme shell <<'SH'
dir=remefs://project/mailer
out="$dir/todo-preview.txt"
if test -f "$out"; then
  echo "文件已存在 $out"
else
  echo '待办预览' > "$out"
  rg -n -g '*.md' '^TODO ' "$dir" | head -n 10 >> "$out"
  cat "$out"
fi
SH
```

核对原话时，按引用的 `ranges` 读取 `resource_path`，并将 `expected_generation` 设为引用的 `generation`。引用过期或无权读取时说明情况。

### 用 Python CodeAct 跨文件分析

在 WASI 沙箱中使用内置的 `reme` 对象，无法访问宿主文件或网络。下面分别统计 TODO 行数、按文本分组找出重复任务。

```bash
reme python code="print(sum(1 for _ in reme.iter_grep('^TODO ', 'remefs://project/mailer', glob='*.md')))"

reme python <<'PY'
locations = {}
for hit in reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md"):
    locations.setdefault(hit.text.strip(), []).append((hit.path, hit.line))
for task, sources in locations.items():
    if len(sources) > 1:
        print(task, sources)
PY
```

用 `reme.grep` 预览时检查 `truncated`。完整统计要遍历完自动翻页的 `reme.iter_grep`、`reme.iter_lines` 或 `reme.iter_find`。回看上下文，确认是否确为同一任务。

### 用 apply_patch 新建、编辑和删除 UTF-8 文件

先读已有记录。偏好按适用范围保存，项目决定放在对应项目。`Add File` 可能覆盖文件，先确认新路径未被占用。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/retry.md
+# 重试验证
+TODO 验证用同一消息 ID 重试的结果
*** Update File: remefs://project/mailer/tue.md
@@
 TODO 追踪邮件 42
-TODO 验证用同一消息 ID 重试的结果
+见[重试验证](retry.md)。
*** End Patch
PATCH
```

用 `@@` 开始修改块。行首空格保留原文，`-` 删除，`+` 新增（包括空行）。标记后保留原有缩进。

删除已核实的草稿时，在补丁起止标记之间只写 `*** Delete File: remefs://project/mailer/draft.md`。已有本地补丁可用 `reme apply_patch < changes.patch` 提交。

修改按顺序执行，失败不回滚。核对文件，只重试未完成的修改。

### 其他文件操作

| 场景 | 命令 |
| --- | --- |
| 查看图片 | `reme view_image path=remefs://project/mailer/board.png` |
| 上传 | `reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md` |
| 下载 | `reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"` |
| 浏览当前目录的文件头 | `reme list_frontmatter path=remefs://project/mailer` |
| 更新单个字段 | `reme update_frontmatter path=remefs://project/mailer/plan.md key=stage value=review` |

本机文件用物理绝对路径。确认覆盖才传 `overwrite=true`。

## 3. 用 search 检索已索引的笔记

用有辨识度的错误码、函数名或短语查 Markdown，多个词可能只命中一部分。查精确文本、正则、未索引文件或遇到索引重建时，用 Shell 的 `rg`。

```bash
reme search query="timeout" limit=5
reme search path=remefs://project/mailer 'tags=["mail","retry"]' query="mail accepted" context_lines=1
```

`limit` 按文件计数，`context_lines` 指定命中前后各保留几行。先按标签筛选，默认匹配任一项，`tag_match=all` 要求全部匹配。仅按标签翻页时省略 `query`，设置 `page`。按返回的路径和行号用 Shell 的 `sed -n` 核对原文。

| 场景 | 命令 |
| --- | --- |
| 常用标签 | `reme list_tags path=remefs://project/mailer order_by=file_count order=desc` |
| 查找引用此文件的笔记 | `reme traverse path=remefs://project/mailer/plan.md direction=backward depth=1`（查出链用 `direction=forward`） |

## 4. 获取和处理提醒

以接收方身份运行 `reme manage_reminder action=list` 获取待处理提醒，紧急事项在前。查询不改变状态。

| 目标 | 在 `reme manage_reminder` 后追加 |
| --- | --- |
| 查看已处理或全部提醒 | `action=list status=read` 或 `action=list status=all` |
| 查看回执 | `action=list notice_id=NOTICE_ID` |
| 标记为已处理 | `action=mark_read notice_id=NOTICE_ID` |

使用各条提醒返回的 `notice_id`。合并相关进展，保留需用户决定的事项。尚未核实或未送达的提醒保持待处理。`read` 表示 Agent 已处理，用户是否已读看 `user_read_at`。

## 5. 管理 Context Agent

用 `reme manage_agent action=list` 查看哪些 Agent 已启用、正在运行或有待处理输入。`paths` 填来源机器上的绝对工作目录。

| 目标 | 在 `reme manage_agent` 后追加 |
| --- | --- |
| 启用并继续处理积压输入 | `action=enable agent_name=auto-dream` |
| 停用并取消当前运行 | `action=disable agent_name=auto-dream` |
| 查看绑定（访问受限时仅此项可用） | `action=list_projects` |
| 追加目录，首次绑定时创建项目 | `action=bind project_name=mailer 'paths=["/work/mailer"]'` |
| 替换全部绑定 | `action=replace project_name=mailer 'paths=["/work/mailer","/work/review"]'` |
| 解除指定绑定 | `action=unbind project_name=mailer 'paths=["/work/review"]'` |
| 查看生效的任务及来源 | `action=get_task agent_name=auto-dream` |
| 替换整个模板 | `action=update_task agent_name=auto-dream < task.md` |
| 恢复内置任务 | `action=reset_task agent_name=auto-dream` |

只管理某个已绑定项目时，在后三行用 `project_name=mailer` 替换 `agent_name=auto-dream`。修改前先读原模板。可选的 `TASK.md` 完整替换默认任务，可用 `{memory_dir}` 和 `{path}` 引用目录和摘要。

## 6. 系统工具

| 场景 | 命令 |
| --- | --- |
| 启动和索引就绪状态 | `reme health_check cli_json=true` |
| 可用操作、参数和默认值 | `reme help` |
| 服务版本 | `reme version` |

远程连接时传 `host=… port=…`，并设置环境变量 `REME_API_TOKEN`。
