# 从线索查回原文

在[快速开始](./quick_start.md)的工作区里，周一写的是 `timeout`，周二用的是 `timed out`。试着分别找出两段。

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/mailer/*.md"
```

![由关键词、标签和链接回到原文](../figure/reme5/index.svg)

## 用标签缩小范围 {#tags}

当同一个意思有多种写法，可以给笔记设置一致的标签。在示例工作区执行以下命令。第一条会替换整组标签，已有笔记请先合并要保留的标签。

```bash
reme update_frontmatter path=remefs://project/mailer/tue.md key=memory_tags 'value=["mail"]'
```

多人编辑时，读笔记前先在 [Python](./python.md) 中用 `reme.stat(path).version` 取版本，再把它作为 `expected_version` 传给 `update_frontmatter`。只改正文也会改变版本。

发生冲突时，HTTP CLI 的完整响应（`cli_json=true`）中，`metadata.file_system.error.code` 为 `file_conflict`。如果服务端读取文件时发现版本已经过期，`error.details.current_version` 会给出当时读到的版本。确定要覆盖整组标签时，可用这个版本重试。如果标签取决于已有标签或正文，先取最新版本、重读笔记，再提交完整标签列表。服务端会保留正文，无需回传。

标签索引异步刷新。稍后再查询，预期会看到标签 `mail` 和 `remefs://project/mailer/tue.md`。若结果暂时为空，先检查文件头，再稍后重试。

```bash
reme list_tags path=remefs://project/mailer
reme search 'tags=["mail"]'
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

`traverse` 查询其他文件指向周二笔记的链接。没有建立链接时，结果可能为空。纯文本行号不会自动成为图上的边。详见[索引 Skill](./reference/skills.md)。

## 验证反向链接

补丁头用完整的 `remefs://` 路径，正文用相对链接。写入后等索引刷新再查询。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/links.md
+[See Tuesday](tue.md)
*** End Patch
PATCH
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

结果中应出现 `remefs://project/mailer/links.md -> remefs://project/mailer/tue.md`。修改文件头可能会让正文行号后移，引用前请重新核对原文。

## 搜不到时

先用 `cat` 确认文件和路径，再核对当前预设的索引范围。关键词、标签和图谱从文件派生。写入后到下一次刷新之间会有延迟。检查应用日志中的索引刷新结果，先保留工作区原文。
