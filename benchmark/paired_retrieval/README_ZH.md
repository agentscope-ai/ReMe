# 问题变了，首条结果会变吗？

[English](README.md)

旅行预算从 3000 美元改成 2000 美元。两份笔记都能进入前五，但问当前预算和以前的预算时，
排在第一位的证据应该不同。这项离线检查用 `search` Job 在同一份历史上提出两个问题。

按[贡献指南](../../CONTRIBUTING_ZH.md)安装 ReMe 后，在仓库根目录运行。

```bash
python -m benchmark.paired_retrieval
python -m benchmark.paired_retrieval --backend sqlite
```

每次只启用 file-system 插件，在临时工作区生成 12 组历史。对旅行预算、会议时间和收货地址，
分别调换哪份笔记重复主题词、哪个文件名排在前面。每组含两份带日期的笔记和五份干扰笔记。
另做一组词面匹配对照，在每个问题中补上对应月份，提供额外检索线索。查询均不含预期答案。

七份笔记都包含主题词，五份干扰笔记各含一个主题词。笔记里没有 current 或 previous，
所以关键词检索可能给两个问题返回相同的顺序。

两组条件分别报告计数。证据必须同时匹配目标文件和记载事实的行号。没有结果的查询也计入总数。

- 在 `queries` 次查询中，`target_at_5` 统计前五命中目标版本的次数，`target_first` 统计目标排第一的次数。
- `previous_first` 和 `current_first` 分别统计历史问题与当前问题首条命中的次数，各有 `pairs` 次查询。
- 在两个版本都进入前五的 `both_at_5` 次查询中，`target_before_other` 统计目标排在另一版本前面的次数。
- 在 `pairs` 组历史中，`pairs_both_first` 统计两个问题各自的目标证据都排第一的组数。

这项诊断只测合成笔记的证据顺序，不调用模型、不对答案评分，仍需单独完成工作流和权限检查。
