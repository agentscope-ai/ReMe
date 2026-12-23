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

`apply_patch` 的 `patch` 参数接收整段补丁。已有正文用上下文定位。新文件用 `*** Add File`，改名用 `*** Move to`，删除用 `*** Delete File`。假设后续测试已经确认重启后仍能去重，下面的补丁就能更新示例主题。实际使用时换成新证据的真实出处。

```text
*** Begin Patch
*** Update File: remefs://project/mailer/重试验证.md
@@
-这能解释重复投递的一种原因。还没有原故障两次请求的编号，不能确定线上也走了这条路径。重启后是否仍有去重记录也没测。
+这能解释重复投递的一种原因。还没有原故障两次请求的编号，不能确定线上也走了这条路径。
+
+后续测试中，重启后复用相同编号仍只投递一次。
+`resource_path=remefs://resource/codex/s42.jsonl generation=g1 turn_id=t8 ranges=[[4,6]]`
*** End Patch
```

省略 YAML 文件头和分隔线。入口由系统提供，空入口用 `*** Update File`、`@@` 和新增行写入。只原地修改 `SUMMARY.md` 正文，别移走、删除或覆盖它。多文件补丁中途失败时，先看已经改了哪些文件，再补未完成部分。

## 改一篇主题的文件头

`update_frontmatter` 每次传一个字段。数组整体替换，冲突时重读最新内容后合并。

```json
{"path":"remefs://project/mailer/重试验证.md","key":"description","value":"重启前后复用原请求编号都只投递一次。"}
```

```json
{"path":"remefs://project/mailer/重试验证.md","key":"memory_tags","value":["重试","去重","重启"]}
```

`SUMMARY.md` 只放 Markdown 正文，不对它调用文件头写入工具。
