---
name: reme-fs-mcp
description: 查工具用法和示例。核对原文和配图，按标签和链接找笔记，用 list_frontmatter 浏览主题、apply_patch 改正文、update_frontmatter 改主题文件头。
---

# 在 ReMeFS 里查证和编辑

工具名以当前会话为准。下面用短名表示操作。文件工具用完整的 `remefs://` 路径，正文中的链接用相对路径。示例目录请替换成本次入口所在目录。

## 查证材料

- 本批次提供 `read_inbox` 时，用空参数 `{}` 调用。业务消息直接看 `items`。会话中一轮可能有多段，把每段的 `item["reme_shell"]` 原样传给 Shell。用 `item.get("reme_view_image", [])` 找配图，按需逐张把 `path` 传给 `view_image`。按本批给出的范围读取。旧笔记里的引用不授予额外读取权限。被省略的文字无法恢复。
- 用 `shell` 查看文件，例如 `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`。用 `python` 比较数据。Shell 允许且 Python Job 已启用时，可在 `cmd` 里用 `python -c` 或 `python3 -c`。WASI 沙箱已预置 `reme`。如果服务改用宿主机执行，只运行可信代码。来源和技能只读。摘要用 `apply_patch` 原地修改。
- 用 `list_frontmatter` 传目录或单文件，例如 `{"path":"remefs://project/mailer"}`。目录只列直接子文件，返回 `filename`、`path`、`frontmatter`，不含正文。空文件头会得到 `{}`。
- `search` 可以按词或标签找文件，`list_tags` 可看已有标签。`traverse` 查链接，`forward` 查去向，`backward` 查谁引用了它。查不到刚写的内容时直接看文件。

## 改正文

把完整补丁放在 `apply_patch` 的 `patch` 参数里。下面两个例子分别演示新建和更新。实际使用时换成本批目录、正文和真实出处。补丁里省略 YAML 文件头和分隔线。

新建主题用 `*** Add File`，每行正文前加一个 `+`，省略 `@@`。系统已创建的空摘要用 `*** Update File` 和 `@@` 原地填写。

```text
*** Begin Patch
*** Add File: remefs://project/mailer/重试验证.md
+自动重试复用原请求编号，主动重发才换新编号。客户端超时后，服务端可能已经接收了邮件。
+
+同一进程内，复用编号只投递一次，换新编号会再投递一封。重启后还没测。原故障缺少请求编号，线上原因未确认。
+
+## 依据
+
+- 投递约定 `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
+- 同进程测试 `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
+Mailer 自动重试复用原请求编号，用户主动重发才换新编号。同一进程内已验证去重，重启后还没测，先不增加重试次数。见 [[./重试验证.md|验证条件]]。
*** End Patch
```

新测试确认重启后也能去重。把主题和摘要中的待验证改成结果，保留未解决的线上原因和原有约束，再更新下方示例中的文件头。

```text
*** Begin Patch
*** Update File: remefs://project/mailer/重试验证.md
@@
-同一进程内，复用编号只投递一次，换新编号会再投递一封。重启后还没测。原故障缺少请求编号，线上原因未确认。
+同一进程内和重启后，复用编号都只投递一次。同一进程内换新编号会再投递一封。原故障缺少请求编号，线上原因未确认。
@@
 - 同进程测试 `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
+- 重启测试 `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
-Mailer 自动重试复用原请求编号，用户主动重发才换新编号。同一进程内已验证去重，重启后还没测，先不增加重试次数。见 [[./重试验证.md|验证条件]]。
+Mailer 自动重试复用请求编号，手动重发换新编号。已验证重启前后都能去重。重试上限不变。见 [[./重试验证.md|验证条件]]。
*** End Patch
```

只改名时，若 Shell 允许，用 `mv --update=none-fail 源路径 目标路径`。同时改内容时用 `*** Move to` 并附修改块。多文件补丁中途失败时，先看哪些改动已生效，再补未完成部分。

## 删除已合并或失效的主题

例如，`重启待办.md` 只剩上面已完成的检查。读完正文后，用 `traverse` 逐篇查谁引用了它。每次传一个文件路径，别把路径列表拼成字符串。

```json
{"path":"remefs://project/mailer/重启待办.md","direction":"backward"}
```

先把引用改到保留的主题。用 `shell` 的 `cat` 读回改过的文件，确认结果、依据和链接都正确，再单独调用 `apply_patch` 删除旧文件。

```text
*** Begin Patch
*** Delete File: remefs://project/mailer/重启待办.md
*** End Patch
```

## 改一篇主题的文件头

`update_frontmatter` 每次传一个字段。数组整体替换，冲突时重读最新内容后合并。

```json
{"path":"remefs://project/mailer/重试验证.md","key":"description","value":"重启前后复用原请求编号都只投递一次。"}
```

```json
{"path":"remefs://project/mailer/重试验证.md","key":"memory_tags","value":["重试","去重","重启"]}
```

`SUMMARY.md` 只放 Markdown 正文，不对它调用文件头写入工具。
