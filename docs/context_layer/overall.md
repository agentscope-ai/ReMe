# Overall · 从一段对话到可接手的工作

用户在 Codex 排查 Shell 测试，换到 Claude Code 后想继续。接手的 Agent 调用一次 `list_context`，就能同时看到用户偏好、项目约定和最近的会话进展。选中一项再看全文。

> 三条流程和管理工具由 [default.yaml](../../reme/builtin/config/default.yaml) 启用。[项目目录映射](./config.md#projects)与三条流程一起加载。仅需文件和索引时使用 `config=file_system`。实现位置见[代码树](./code.md#code-tree)。

<a id="presets"></a>

## 一份对话，三条预置流程

```text
Codex / Claude Code → Harness Watcher → 一份会话原文 → 各流程的 HarnessInbox
                                                          ↓
                                          按各自进度执行，更新工作区文件
```

| 预置流程 | 实例名 | 一批取哪些轮次 | 整理结果与入口 |
| --- | --- | --- | --- |
| [Auto Memory](./context_agent/auto_memory.md) | `auto_memory` | 同一 `harness + session_id`，允许切换工作目录 | 每个会话一份交接记录，用 [list_context](./tool.md#list-context) 查进展 |
| Dream-Global | `dream_global` | 不分组，按就绪顺序取，可跨会话和工作目录 | 预置主题 `global` 将长期偏好和稳定个人信息写入 `dream_global/OVERVIEW.md`。未确认的放草稿，必要时用 [manage_reminder](./tool.md#manage-reminder) 提醒 |
| Dream Project | `project_context_agent` | 按 `working_directory` 分组，同一工作区可跨 Harness 和会话 | 每个项目一份约定与进展。在[项目 Agent](./config.md#projects) 下配置工作目录，用 [`list_context(type="project")`](./tool.md#list-context) 看概览 |

[Watcher](./harness_watch.md) 按会话保存一份原文，向各实例投递 `harness`、`session_id` 和 `ranges`。[Inbox](./inbox.md#grouping) 按各自规则选批。[准备阶段](./agent.md#prepare) 先补齐[目标目录和 `OVERVIEW.md`](./workspace.md#targets)，再启动 Agent。Agent 用 [`read_inbox()`](./tool.md#read-inbox) 取得整批引用，逐项读取原文。用 [manage_agent](./tool.md#manage-agent) 单独开关流程，共享采集继续运行。

<a id="session-project"></a>

## 怎么从项目找到会话

**会话记住在哪些目录工作过，项目配置说明哪些目录属于同一个项目。** 这里的目录是 Codex 或 Claude Code 每轮开始时的工作目录，与存放交接文件的 `.reme/` 目录分开。

以[五轮对话](./agent.md#project-filter)和[项目配置](./config.md#projects)为例，`/work/ReMe2` 和 `/work/ReMe3` 都属于 `reme`，`/work/Axon2` 属于 `axon`。

| 会话 | Auto Memory 文件头保存的 `working_directories` | 查询时匹配的 `project_names` |
| --- | --- | --- |
| `codex/abc` | `["/work/ReMe2", "/work/Axon2", "/work/ReMe3"]` | `["reme", "axon"]` |
| `claude_code/def` | `["/work/ReMe2"]` | `["reme"]` |
| `claude_code/xyz` | `[]` | `[]` |

调用 [`list_context(type="session", project_name="reme")`](./tool.md#list-context) 可以找到 `abc` 和 `def`。即使 `abc` 命中了两个 ReMe 目录，也只列一次。查 `axon` 也能找到 `abc`，两个项目共用这一份会话记录。命中一个项目就显示完整的会话摘要、入口、所有工作目录和项目名。

[准备阶段](./agent.md#prepare) 用代码汇总工作目录，[`context_index`](./code.md#context-index) 根据当前绑定计算项目名。重新加载项目配置后，索引按新映射更新历史会话的关联，无需改写交接文件或调用模型。Dream Project 仍按每轮的目录分别整理，只有属于 `reme` 的轮次才会写进 `reme` 项目概览。

<a id="handoff"></a>

## 一个接口查看全部概览

[`list_context()`](./tool.md#list-context) 按组返回摘要。下面模拟同一次调用的展示结果。

| 分组 | 对象 | `description` 摘要节选 | `origin_path` |
| --- | --- | --- | --- |
| `global` | 全局偏好 | 用中文，先讲结论，再按需展开 | `remefs://dream_global/OVERVIEW.md` |
| `project` | reme | 测试报告需列出失败用例 | `remefs://project/reme/OVERVIEW.md` |
| `session` | codex / abc | 管道测试已通过，重定向失败仍待复现 | `remefs://auto_memory/codex/abc/OVERVIEW.md` |

[`context_index`](./code.md#context-index) 独立维护三类入口。全局一条，每个项目一条，会话按最近活动时间降序。三类各自分页，每页最多 20 条。每条会话返回 `harness`、`session_id`、`working_directories`、`project_names`、`description` 和 `origin_path`。

不知道会话 ID 时，可先按 Harness 查看数量，再列出某个 Harness 最近的会话。

```python
list_context(type="session", group_by="harness")
list_context(type="session", harness="codex", limit=20, page=1)
```

摘要足够时无需读文件。要接手上表中的会话，取返回的 `origin_path`，调用 [`reme_shell`](./tool.md#shell) 读取概览。

```python
reme_shell(cmd="cat 'remefs://auto_memory/codex/abc/OVERVIEW.md'")
```

短记录可直接读完。长记录先看到[同目录索引](./skill.md#record)，再用 `cat` 读选中的详情。

如果只记得关键词，用 [`reme_search(query="redirection", path="remefs://auto_memory")`](./tool.md#search) 查会话记录。要核对原话，用 [Shell](./tool.md#shell) 在记录的 `resource_path` 上先用 `grep -n` 定位，再用 `sed -n` 读相邻几行。两次都把引用中的 `generation` 传给 `expected_generation`。

<a id="files"></a>

## 工作区里保存什么

[Workspace](./workspace.md) 列出 [ReMeFS 中的会话和项目记录](./workspace.md#remefs)，以及[采集进度、收件箱和索引快照](./workspace.md#local)的保存位置。

[配置](./config.md)决定目录和权限，[技能](./skill.md)约定正文写法。工作区文件是事实来源，上下文索引、关键词索引、标签索引和文件图都可重建。列表按整段会话展示，打开文件时单独校验路径权限。核心三条流程只订阅 Harness 对话，不采集独立截图。

## 怎样验收

- 用[同一组五轮对话](./agent.md#project-filter)核对三种选批结果。切换工作区不拆会话，跨会话不打乱 Dream-Global 的输入顺序。同项目两个工作区分批写入，后一次更新保留前一次的记录。
- 第一次调用模型前，目标目录和入口已可读。重试同一批不改文件版本。新目录只追加一次，未知目录不覆盖已有值。空批次不建文件，准备失败不启动模型、不确认输入。
- 短记录只有 `OVERVIEW.md`。拆分后，入口能链接到所有同目录详情。只改详情时，若进展使原摘要过时，再更新列表摘要。`origin_path` 保持不变。
- 会话关联 `reme` 和 `axon` 时，命中任一个就显示完整摘要、入口、所有工作目录和项目名。入口和两个项目均不可见时，才从列表、分组和计数中移除这条会话。
- 同一会话的原文清理后又从第 1 行开始写入，旧代次引用返回 `source_expired`，新代次引用能读到新消息。
- 同时有 1 个全局主题、1 个项目和 21 个可见会话时，首屏分别显示 1、1、20 条。`list_context(type="session", page=2)` 只返回余下的 1 条。修改标签或重建索引不改变会话顺序。
- 只更新 Harness 活动时间，下一次增量刷新后会话即可前移。
- 原文过期后重建索引，仍能通过 `reme` 找到 `abc` 和 `def`。从 `projects.reme` 移除 `/work/ReMe2` 并重启后，`abc` 仍通过 `/work/ReMe3` 命中，`def` 的项目列表变为空。恢复该配置并重启后，`def` 再次出现在结果中。两份会话文件和项目文档都保持原样。
- 同一个项目可配置多条路径。重复目录只列一次，同一根目录分配给不同项目时拒绝初始化。默认空配置不匹配任何目录。
- 不同 Harness 可复用会话 ID。同一 Harness 下两个无关会话 ID 冲突时，应报错并保留原文。
- 在 Local 和 SQLite 两种存储下各创建两个会话。只追加其中一个会话，检查另一个[会话 Cursor](./harness_watch.md#cursor) 的版本未变。重启后各自续读，已保存的消息不重复，已入队的轮次不重复，尚未收到的收件箱补收整轮。
- 关闭 Dream-Global 后重启，开关和积压仍然保留。关闭时跳过投递，重开后继续收件，其他流程不受影响。
- 同一次任务失败重试只产生一条提醒。接收助手处理过、渠道已送达、用户已读分别记录。

<a id="extensions"></a>

## 核心验收后再做插件扩展

三条预置流程、收件箱、权限和开关验收通过后，再实现 [Context Layer 插件](./plugin.md)。首个示例是 [Auto Daily](./plugin.md#daily)，复用 Harness Watcher，按授权结合独立截图生成每日工作总结。未启用插件时没有自动日记任务。
