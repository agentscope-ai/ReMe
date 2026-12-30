# 另一个项目会影响笔记排名吗？

[English](README.md) · 简体中文

按[贡献指南](../../CONTRIBUTING_ZH.md)安装开发环境后，在仓库根目录运行以下任一命令。
每条命令输出 JSON，各组使用独立的临时工作区，只启用 `file-system` 插件，无需模型或下载数据。

```bash
python -m benchmark.cross_project_retrieval
python -m benchmark.cross_project_retrieval --backend sqlite
```

## 各组改变了什么？

目标项目 `alpha` 有四项配置。例如，`database.md` 第 2 行写着 `postgres port 5432`。
另有三篇笔记提及 `database`，但没有端口号。宽泛查询 `database port` 在四篇笔记中各命中一个词，
具体查询 `postgres port` 在目标笔记中命中两个词。缓存、后台任务和网关配置采用相同的设计。

基线组只有这 16 个文件。其他组在 `alpha-archive` 中加入 4 或 100 个文件。
同一规模下各组的文件名和词数一致，内容分别是无关词、相同事实或数值不同的同一配置。
查询省略了数值，因此评测只观察关键词重合的影响，不涉及模型如何判断冲突事实。

每组的八条查询各运行三次。`path` 给 `search` 指定项目路径，`grant` 将调用者的权限限定到该项目，
`workspace` 作为对照，不加这两种限制。

## 怎样看一行结果？

比较范围和查询类型都相同的行。每行包含四条查询。

- `ranks` 按文件从 1 开始计名次。文件路径正确且 `passages[].matched_lines` 包含目标原文行号才算命中。前五名未命中记为 `null`。
- `hit_at_1` 和 `hit_at_5` 分别表示首位和前五名的命中比例。`mrr_at_5` 是名次倒数的平均值，未命中按零计。
- `stable_rank` 表示基线已命中的查询中名次不变的比例。丢失命中算变化，基线没有命中时记为 `null`。
- `other_project_rate` 表示至少返回一个 `alpha` 以外文件的查询比例。工作区对照组允许返回其他项目的文件。

[排序实现](../../engine/src/fulltext/search.rs)在限制候选文件范围后仍使用整个索引的词频统计。
仅凭名次变化无法判断是否返回了其他项目的文件。这些合成样本用于对照分析，不设 CI 质量门槛。
