# 从线索查回原文

在[快速开始](./quick_start.md)的工作区里，周一写的是 `timeout`，周二用的是 `timed out`。试着分别找出两段。

```bash
reme search query=timeout limit=5
reme shell cmd="grep -n 'timed out' remefs://project/*.md"
```

## 用标签缩小范围 {#tags}

当同一个意思有多种写法，可以给笔记设置一致的标签。在示例工作区执行以下命令。第一条会替换整组标签，已有笔记请先合并要保留的标签。

```bash
reme update_frontmatter path=remefs://project/tue.md key=memory_tags 'value=["mail"]'
```

标签索引异步刷新。稍后再查询，预期会看到标签 `mail` 和 `project/tue.md`。若结果暂时为空，先检查文件头，再稍后重试。

```bash
reme list_tags path=remefs://project
reme search 'tags=["mail"]'
reme traverse path=remefs://project/tue.md direction=backward depth=1
```

`traverse` 查询其他文件指向周二笔记的链接。没有建立链接时，结果可能为空。示例交接里的纯文本行号不会自动成为图上的边。详见[索引 Skill](./reference/skills.md)。

## 搜不到时

先用 `cat` 确认文件和路径，再核对当前预设的索引范围。关键词、标签和图谱从文件派生。写入后到下一次刷新之间会有延迟。检查应用日志中的索引刷新结果，先保留工作区原文。
