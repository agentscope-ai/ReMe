---
name: index-skill
description: 整理 ReMe 会话、主题或项目记录时，复用主题标签，核实正文里的 Markdown 相对链接。
---

# 维护标签和链接

标签用来找同类记录，链接告诉读者去哪里查依据、复现步骤或后续结果。

## 1. 逐份选标签

先读正文和文件头的标签数组（默认字段为 `memory_tags`），再查看目标目录里已有的标签。把示例路径换成本批的目标目录。

```text
reme_list_tags(path="remefs://auto_memory/codex/abc", order_by="file_count")
```

- `items` 每项是 `[标签名, 文件数]`。想确认某个标签的用法，把标签名传给 `reme_search` 的 `tags` 数组，沿用同一 `path`。
- 保留仍适用的标签，优先复用已有的词。记录讲 Shell 输出重定向，就用 `shell`、`redirection`。只提了一次 `grep`，无需给它打标签。
- 入口标签概括整份记录，子文档只标自己的主题。合并去重，默认每个文件最多 3 个标签，每个最长 64 个字符，以实际配置为准。

## 2. 核实后再加链接

在目标目录里用正文关键词找候选文件。新内容还搜不到时，用 `grep` 查原文。打开候选文件，确认适用条件和结论。

```text
reme_search(query="重定向", path="remefs://auto_memory/codex/abc")
reme_shell(cmd="grep -rn 重定向 remefs://auto_memory/codex/abc")
reme_shell(cmd="cat remefs://auto_memory/codex/abc/verification.md")
```

在子文档里写清楚下一份文件能补充什么。

```markdown
本次测试中，重定向只在只读目录下失败。详见[目录权限对照测试](./verification.md)。
```

工具参数和补丁头用完整的 `remefs://` 路径。正文用相对链接，指向读者可访问的文件。复用已有链接，文件移动或合并后修正旧链接。入口已是索引时，每份子文档只列一行，具体关联写在子文档里。

## 3. 保存并回查

- 正文链接用 `reme_apply_patch(patch=补丁)` 局部修改，保留手写内容和出处。
- 用完整的 JSON 数组更新标签，数组外不要加引号。冲突时重读合并。

```text
reme_update_frontmatter(path=p, key="memory_tags", value=["shell", "redirection"])
```

保存后读回文件，逐一打开改过的链接。仅当入口的 `description` 缺失或过时时才更新。索引刷新后，用 `reme_search(tags=["redirection"])` 按标签查找。用 `reme_traverse(path=p, direction="forward")` 核对引用目标。移动或合并前，用 `reme_traverse(path=p, direction="backward")` 找到需要更新链接的笔记。箭头始终从引用方指向目标。索引暂时查不到时，无需重复写入。
