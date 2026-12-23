---
name: reme-fs-mcp
description: 查工具用法和示例。核对原文和配图，按标签和链接找笔记，用 list_frontmatter 浏览主题、apply_patch 改正文、update_frontmatter 改主题文件头。
---

# 在 ReMeFS 里查证和编辑

工具名以当前会话为准。下面用短名表示操作。文件工具用完整的 `remefs://` 路径，正文中的链接用相对路径。示例目录请替换成本次入口所在目录。

## 查证材料

- `read_inbox` 用空参数 `{}`。业务消息直接看 `items`。会话中一轮可能有多段，把每段的 `item["reme_shell"]` 原样传给 Shell。用 `item.get("reme_view_image", [])` 找配图，按需逐张把 `path` 传给 `view_image`。被省略的文字无法恢复。
- 用 `shell` 查看文件，例如 `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`。需要比较多组数据时可用 `python`。来源和技能只读。
- 用 `list_frontmatter` 传目录或单文件，例如 `{"path":"remefs://project/mailer"}`。目录只列直接子文件，返回 `filename`、`path`、`frontmatter`，不含正文。空文件头会得到 `{}`。
- `search` 可以按词或标签找文件，`list_tags` 可看已有标签。`traverse` 查链接，`forward` 查去向，`backward` 查谁引用了它。查不到刚写的内容时直接看文件。

## 改正文

把完整补丁放在 `apply_patch` 的 `patch` 参数里。下面两个例子分别演示新建和更新。实际使用时换成本批目录、正文和真实出处。补丁里省略 YAML 文件头和分隔线。

新建主题时，`*** Add File` 后直接写以 `+` 开头的正文，每行都带 `+`，不要加 `@@`。

```text
*** Begin Patch
*** Add File: remefs://project/mailer/重试验证.md
+同一进程内，复用编号只投递一次，换新编号会再投递一封。重启后还没测。原故障缺少请求编号，线上原因未确认。
+
+## 依据
+
+- 同进程测试 `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** End Patch
```

已有文件用 `*** Update File` 和 `@@`。假设新测试确认重启后也能去重，直接改写旧结论，保留仍有效的限制和依据。

```text
*** Begin Patch
*** Update File: remefs://project/mailer/重试验证.md
@@
-同一进程内，复用编号只投递一次，换新编号会再投递一封。重启后还没测。原故障缺少请求编号，线上原因未确认。
+同一进程内和重启后，复用编号都只投递一次。同一进程内换新编号会再投递一封。原故障缺少请求编号，线上原因未确认。
@@
 - 同进程测试 `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
+- 重启测试 `resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** End Patch
```

`SUMMARY.md` 已由系统创建。空文件也用 `*** Update File`、`@@` 和新增行。只原地修改正文。主题改名用 `*** Move to`。多文件补丁中途失败时，先看哪些改动已生效，再补未完成部分。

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
