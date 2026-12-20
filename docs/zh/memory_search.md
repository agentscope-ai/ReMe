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

标签索引异步刷新。稍后再查询，预期会看到标签 `mail` 和 `project/mailer/tue.md`。若结果暂时为空，先检查文件头，再稍后重试。

```bash
reme list_tags path=remefs://project/mailer
reme search 'tags=["mail"]'
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

`traverse` 查询其他文件指向周二笔记的链接。没有建立链接时，结果可能为空。纯文本行号不会自动成为图上的边。详见[索引 Skill](./reference/skills.md)。

## 验证反向链接

写入一份带相对链接的新笔记。以下补丁会写入 `project/mailer/links.md`。在演示工作区执行，等索引刷新后再次查询。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: project/mailer/links.md
+[See Tuesday](tue.md)
*** End Patch
PATCH
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

结果中应出现 `project/mailer/links.md -> project/mailer/tue.md`。修改文件头可能会让正文行号后移，引用前请重新核对原文。

## 搜不到时

先用 `cat` 确认文件和路径，再核对当前预设的索引范围。关键词、标签和图谱从文件派生。写入后到下一次刷新之间会有延迟。检查应用日志中的索引刷新结果，先保留工作区原文。
