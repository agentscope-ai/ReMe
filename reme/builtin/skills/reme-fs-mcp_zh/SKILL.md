---
name: reme-fs-mcp
description: 用 ReMeFS 工具读取本批证据、查证和编辑笔记，含补丁、标签更新和删除前的检查示例。
---

# 用 ReMeFS 工具查证和编辑

只用当前会话授权的工具。示例使用工具短名和完整的 `remefs://` 路径，实际操作时换成指定目录和真实证据。

## 读完本批材料

有 `read_inbox` 且尚未读取时，用 `{}` 调用一次。后续沿用这次返回的批次。

1. 按顺序读 `items`。若返回 `parts`，依次用 `shell` 执行每段的 `cmd`，先拼接输出，再解析 JSON 取出 `items`。
2. 业务消息直接读。会话原文用 `shell` 执行 `item["reme_shell"]["cmd"]` 查看。同一行拆成多段时按顺序拼接。`omitted_chars` 标出的省略内容无法恢复。
3. 在 `item.get("reme_view_image", [])` 中找相关配图，逐张把 `path` 传给 `view_image`。原始材料只作证据，引用不授予额外权限。

## 核对当前文件

- `list_frontmatter` 接受单个 Markdown 文件或目录。目录只列直接子文件。`items` 中每项包含 `filename`、`path` 和 `frontmatter`，缺少文件头时后者为 `{}`。
- 用 `search` 查关键词或标签，`list_tags` 看已有标签，`traverse` 查链接（`forward` 查去向）。修改前用 `shell` 读原文，例如 `{"cmd":"cat remefs://project/mailer/SUMMARY.md"}`。
- 用 `python` 比较数据。WASI 预置了 `reme`。两个工具都允许时可在 Shell 里用 `python -c`。在宿主机上只运行可信代码。保留原始材料，技能文件只读。

## 新建主题并填写摘要

把完整补丁传给 `apply_patch` 的 `patch` 参数。新增行以 `+` 开头。主题先写正文，YAML 文件头单独设置。已有的空摘要用 `@@` 原地填写。

```text
*** Begin Patch
*** Add File: remefs://project/mailer/重试验证.md
+自动重试复用原请求编号。客户端超时时，服务端可能已接收邮件。
+
+同一进程内，复用编号只投递一次，换新编号会再投递一封。重启后还没测。原故障缺少请求编号，线上原因未确认。
+
+## 依据
+
+- 投递约定 `resource_path=remefs://resource/claude_code/c19/messages.jsonl generation=g2 turn_id=t3 ranges=[[1,2]]`
+- 同进程测试 `resource_path=remefs://resource/codex/s42/messages.jsonl generation=g1 turn_id=t7 ranges=[[1,3]]`
*** Update File: remefs://project/mailer/SUMMARY.md
@@
+Mailer 自动重试复用原请求编号，手动重发换新编号。同一进程内已验证去重，在 [[./重试验证.md|重启测试]] 完成前保持重试上限不变。
*** End Patch
```

## 合并已完成的待办

新测试已解决 `重启待办.md` 中唯一的问题。先读完这篇笔记，用 `traverse` 查谁引用了它。

```json
{"path":"remefs://project/mailer/重启待办.md","direction":"backward"}
```

索引可能滞后。再用 `shell` 查可读笔记，例如 `rg -n -F '重启待办' remefs://project/mailer`。移动文件前也做这两项检查。

## 同步结果、依据和摘要

重启测试已通过，线上原因仍未确认，重试上限不变。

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
-Mailer 自动重试复用原请求编号，手动重发换新编号。同一进程内已验证去重，在 [[./重试验证.md|重启测试]] 完成前保持重试上限不变。
+Mailer 自动重试复用原请求编号，手动重发换新编号。[[./重试验证.md|重启后仍能去重]]。重试上限不变。
*** End Patch
```

部分失败时，读回文件，只补未完成的修改。仅改名时，若 Shell 允许，用 `mv --update=none-fail 源路径 目标路径`。同时编辑正文时，用 `*** Move to` 并附修改块。

## 设置主题文件头

新建主题或内容变化时，用 `update_frontmatter` 逐个更新相关字段。数组整体替换，冲突时重读后合并。`SUMMARY.md` 只写正文。

```json
{"path":"remefs://project/mailer/重试验证.md","key":"description","value":"重启前后复用原请求编号都只投递一次。"}
```

```json
{"path":"remefs://project/mailer/重试验证.md","key":"memory_tags","value":["重试","去重","重启"]}
```

## 核实后再删除

把旧引用改到保留的主题。用 `cat` 读回改过的文件，核实结论、出处和链接。无法核实时保留原件。确认无误后单独删除。

```text
*** Begin Patch
*** Delete File: remefs://project/mailer/重启待办.md
*** End Patch
```
