# Tool · ReMe Core 与 Context Layer

[ReMe Core](#reme-core) 提供通用文件和检索工具。[Context Layer](#context-layer) 用这些工具整理上下文，对外提供四个工具，后台任务另用 `read_inbox` 读取本批输入。下面列出这套设计涉及的 13 个工具。

例如，先用 `list_context` 选会话，再把返回的 `origin_path` 交给 `shell` 读正文。后台 Agent 先用 `read_inbox` 取本批行号，再用 `shell` 按行读原文。

配置使用原始 Job 名。下表的 Step 列对应 YAML 中的 `backend` 注册名，实现位置见[功能与代码对照](./code.md#feature-map)。Agent 和 MCP 调用时加 `reme_` 前缀。实际可用范围由服务配置、`job_tools` 和调用权限共同决定。

<a id="reme-core"></a>

## 1. ReMe Core 工具

通用工具按授权操作文件或索引，可独立于 Context Agent 使用。八个通用工具均在 [file_system.yaml](../../reme/builtin/config/file_system.yaml) 中配置。

| Job | Step | Agent / MCP 工具名 | 用途 |
| --- | --- | --- | --- |
| [shell](#shell) | `fs_shell_step` | `reme_shell` | 用 `cat`、`sed`、`grep` 等命令读取和检索文件 |
| view_image | `fs_view_image_step` | `reme_view_image` | 按路径查看图片 |
| python | `fs_python_step` | `reme_python` | 用 Python SDK 按版本读写文件 |
| apply_patch | `fs_apply_patch_step` | `reme_apply_patch` | 用补丁新增、修改或删除文本文件 |
| [search](#search) | `search_step` | `reme_search` | 按正文关键词或标签检索 Markdown |
| list_tags | `list_tags_step` | `reme_list_tags` | 列出标签及可见文件数 |
| traverse | `traverse_step` | `reme_traverse` | 沿 Markdown 链接查找引用和被引用的文件 |
| [update_frontmatter](#update-frontmatter) | `update_frontmatter_step` | `reme_update_frontmatter` | 按版本更新一个 Markdown 文件头字段 |

`update_frontmatter` 负责校验可写字段、值和文件版本。[record-skill](./skill.md#record) 规定如何概括进展，[index-skill](./skill.md#index-skill) 规定如何选标签。

默认配置还提供 `upload`、`download`（需客户端传输通道）以及 `help`、`health_check`、`version`。这些通用 Job 未加入三个预置 Agent 的工具列表。

<a id="shell"></a>

### 1.1 shell

用现有 [`shell` Job](../../reme/builtin/config/file_system.yaml) 读取 ReMeFS 文件。下表使用 Agent 和 MCP 的工具名 `reme_shell`。

| 参数 | 类型 | 来源 | 必填 | 用途 |
| --- | --- | --- | --- | --- |
| `cmd` | string | 调用方 | 是 | 将非空 `origin_path` 按 Shell 规则转义为一个路径参数。每次调用从工作区根目录开始 |
| `expected_generation` | string | 调用方 | 回查会话原文时必填 | 用引用保存的 `generation` 校验原文。当前批次按 `read_inbox()` 的命令原样读取时由运行时核对 |
| `execution_timeout` | number 或 null | 调用方 | 否 | 正数超时秒数，默认 `null` |
| `scope` | CallScope | 系统 | 是 | 文件 Step 与 FileSystem 共同限制命令和可读路径 |

| 场景 | 调用示例 | 预期结果 |
| --- | --- | --- |
| 读会话概览 | `reme_shell(cmd="cat 'remefs://auto_memory/codex/abc/OVERVIEW.md'")` | 读取含文件头的 Markdown，短记录直接给出正文，长记录给出同目录索引 |
| 只看前 20 行 | `reme_shell(cmd="sed -n '1,20p' 'remefs://project/reme/OVERVIEW.md'")` | 从第 1 行读到第 20 行，包含两端 |
| 按索引读详情 | `reme_shell(cmd="cat 'remefs://auto_memory/codex/abc/verification.md'")` | 相对链接按概览所在目录解析，只读选中的文件 |
| 在会话原文中定位字样 | `reme_shell(cmd="grep -n '输出重定向' 'remefs://resource/codex/abc.jsonl'", expected_generation="g1")` | 在[示例原文](./context_agent/auto_memory.md#expand)中命中第 37 行 |
| 核实用户原话 | `reme_shell(cmd="sed -n '37,40p' 'remefs://resource/codex/abc.jsonl'", expected_generation="g1")` | 核对原文代次和授权后读取证据行 |

[默认预设](../../reme/builtin/config/default.yaml)回查原文时每次指定一个会话文件。原文追加新消息仍可使用原引用。文件已清理、代次不符或原文版本与采集记录不一致时返回 `source_expired`。旧记录缺少代次时无法确认原文，不要用当前代次补填。

`origin_path` 为 `null` 时只展示摘要或「待整理」，不猜测路径。每个详情和原文都要单独鉴权。文件内容中的命令只当作文本。

<a id="search"></a>

### 1.2 search

复用现有 [`search_step`](../../reme/steps/index/search.py)。[配置索引目录](./config.md#config)并完成索引更新后，`reme_search` 能查到 `OVERVIEW.md` 和同目录的详情。BM25 按关键词对正文片段排序。文件头中的 `memory_tags` 用于筛选，单独写在 `description` 里的词不会命中正文。

| 参数 | 类型 | 来源 | 必填 | 用途 |
| --- | --- | --- | --- | --- |
| `query` | string | 调用方 | 与 `tags` 至少提供一项 | 搜正文，返回文件路径、行号和匹配片段 |
| `tags` | string[] | 调用方 | 同上 | 单独使用返回带标签的文件列表。与 `query` 同用时先按标签筛选 |
| `tag_match` | string | 调用方 | 否 | 默认 `any`，`all` 要求同时具备给出的标签 |
| `path` | string | 调用方 | 否 | 在授权且已索引的范围内限定目录或文件 |
| `limit` | integer | 调用方 | 否 | 默认 5。按关键词限制命中文件数，只按标签时每页最多 1000 个文件 |
| `context_lines` | integer | 调用方 | 否 | 有 `query` 时，每处命中前后各取几行，默认 2 |
| `page` | integer | 调用方 | 否 | 仅按标签查文件时使用，从 1 开始 |

| 场景 | 调用示例 | 预期结果 |
| --- | --- | --- |
| 哪些会话记录提到了重定向 | `reme_search(query="redirection", path="remefs://auto_memory")` | 返回相关的正文片段，包括[会话 abc 的标题](./context_agent/auto_memory.md#output) |
| 只看带 Shell 标签的命中 | `reme_search(query="redirection", tags=["shell"], path="remefs://auto_memory")` | 在带 `shell` 标签的会话记录中按相关性排序 |
| 按两个标签查文件 | `reme_search(tags=["shell","redirection"], tag_match="all", page=1)` | 返回同时带两个标签的文件路径、标签和分页信息 |

`path="remefs://project/reme"` 只查该项目目录下的记录。要看关联会话，用 [`list_context(type="session", project_name="reme")`](#list-context)。要核实当时说了什么，从记录取得 `resource_path`、`generation` 和证据行号，再用 [`reme_shell`](#shell) 查原文。

<a id="update-frontmatter"></a>

### 1.3 update_frontmatter

一次设置一个顶层字段。下表中 `p` 代表 `remefs://auto_memory/codex/abc/OVERVIEW.md`。[record-skill](./skill.md#record) 在正文、链接和[标签](./skill.md#index-skill)都保存后，最后更新 `description`。单文件和拆分后的索引都用几句话概括全部内容及当前进展。

| 参数 | 类型 | 来源 | 必填 | 用途 |
| --- | --- | --- | --- | --- |
| `path` | string | 调用方 | 是 | 已存在、可读写的 `remefs://` Markdown 文件 |
| `key` | string | 调用方 | 是 | 单个允许修改的顶层键，例如 `description`、`memory_tags` |
| `value` | 按字段校验 | 调用方 | 是 | `description` 接受字符串，`memory_tags` 接受完整字符串列表。其他字段按记录约定校验 |
| `expected_version` | string | 调用方 | 是 | 对应本次修改依据的文件版本 |
| `scope`、字段规则 | 授权与配置 | 系统注入 | 是 | 约束文件和可写键，校验来源身份、标签键和上限 |

| 场景 | 调用示例 | 预期结果 |
| --- | --- | --- |
| 查现有标签后更新 | `update_frontmatter(path=p, key="memory_tags", value=["shell","redirection"], expected_version="v1")` | 用核对过的完整列表替换该键，规范化、去重后按标签配置校验 |
| 最后更新概览摘要 | `update_frontmatter(path=p, key="description", value="正在排查 Shell 输出重定向失败。管道测试已通过，重定向问题尚未复现。下一步在空工作区复测并记录路径和权限。", expected_version="v2")` | 只改入口的摘要，保留已有标签和正文。缺文件头时创建 |
| 只修改了平行文档 | `update_frontmatter(path=p, key="description", value="重定向失败已复现。正在核对目标文件的写权限。", expected_version="v3")` | 使用入口最新版本，摘要反映详情中的新进展 |
| 清空标签 | `update_frontmatter(path=p, key="memory_tags", value=[], expected_version="v4")` | 只清空标签，正文和其他头字段不变 |
| 用旧版本更新 | `update_frontmatter(path=p, key="description", value="仍需复现", expected_version="v1")` | 报版本冲突，重读后合并并重新概括 |
| 尝试改写来源 | `update_frontmatter(path=p, key="resource_path", value="remefs://resource/codex/other.jsonl", expected_version="v5")` | 来源字段由运行时校验，拒绝改指其他会话 |
| 尝试指定会话目录或项目 | `update_frontmatter(path=p, key="working_directories", value=["/work/Axon2"], expected_version="v5")` | 拒绝修改。会话目录由Context Agent 维护，`project_names` 也不属于可写字段 |

按版本原子更新，保留正文和其他字段。YAML 损坏、重复键、类型不符或超限时报错。返回 `path`、`version`、`changed`，内容未变保留原版本，实际变更触发现有索引更新流程。

<a id="context-layer"></a>

## 2. Context Layer 工具

以下五项在 [default.yaml](../../reme/builtin/config/default.yaml) 中配置。前四项按角色对外提供，`read_inbox` 只绑定给已领取批次的任务。接手会话的助手可直接从 [`list_context`](#list-context) 开始。

| Job | Step | Agent / MCP 工具名 | 用途 |
| --- | --- | --- | --- |
| [list_context](#list-context) | `list_context_step` | `reme_list_context` | 查看全局、项目和会话概览 |
| [list_projects](#list-projects) | `list_projects_step` | `reme_list_projects` | 查看当前配置中可见的项目和工作目录 |
| [manage_agent](#manage-agent) | `manage_agent_step` | `reme_manage_agent` | 查看和开关 Context Agent |
| [manage_reminder](#manage-reminder) | `manage_reminder_step` | `reme_manage_reminder` | 按角色发起和处理提醒 |
| [read_inbox](#read-inbox) | `read_inbox_step` | `reme_read_inbox` | 读取当前任务已领取的输入引用 |

<a id="list-context"></a>

### 2.1 list_context

**所有参数可选，无 `action`。** 省略 `type` 时默认列出三类概览。带筛选或分组条件时默认查会话。三类独立分页，`page` 从 1 开始，`limit` 默认 20，范围 1–20。系统注入 `scope` 和 [`context_index`](./code.md#context-index)，查询不会启动模型或推进收件进度。

| 用途 | 参数 | 调用示例 | 返回结果 |
| --- | --- | --- | --- |
| 看全部概览 | 无 | `list_context()` | `global`、`project`、`session` 各一页 |
| 看全局偏好 | `type="global"` | `list_context(type="global")` | 至多一条全局摘要 |
| 看项目概览 | `type="project"`，可选 `project_name` | `list_context(type="project", project_name="reme")` | 每个项目一条摘要，按项目名升序 |
| 翻最近会话 | `type="session"`，可选 `limit`、`page` | `list_context(type="session", limit=1, page=2)` | 按最近活动时间倒序，示例第 2 页是 `xyz` |
| 找某个会话 | `harness`、`session_id` 可单独筛选，一起传可唯一定位 | `list_context(harness="codex", session_id="abc")` | `session.items` 中至多一条 |
| 按项目找会话 | `project_name` | `list_context(type="session", project_name="reme")` | 任一工作目录匹配即返回整段会话，多个目录命中也只列一次 |
| 按 Harness 看数量 | `group_by="harness"` | `list_context(type="session", group_by="harness")` | 每组的 `harness` 和 `session_count` |
| 展开一组 | `harness` | `list_context(harness="codex")` | 示例只返回 `abc` 的会话摘要 |

`harness`、`session_id` 和 `group_by` 只用于会话。`project_name` 按[项目 Agent 配置](./config.md#projects)筛选会话，显式选 `type="project"` 时按项目名查概览。指定 `type` 后只返回该类的同名顶层键。

**会话明细中的两个列表**由代码根据整段会话生成，按项目查询也会保留其他项目和工作目录。按 Harness 分组时仍只返回组名和会话数。

| 返回字段 | 类型 | 含义 |
| --- | --- | --- |
| `working_directories` | `string[]` | 会话用过的工作目录，按首次出现顺序去重。保留尚未绑定的目录，全部未知时返回 `[]` |
| `project_names` | `string[]` | 按目录顺序匹配当前项目配置，按首次命中顺序去重。无匹配时返回 `[]`。这是会话关联的项目集合，不能按下标与目录一一对应 |

以[五轮对话](./agent.md#project-filter)中的三个会话为例。当前只有 `reme` 生成了项目概览。最近活动顺序为 `abc`、`xyz`、`def`，`list_context(limit=1)` 在每类中各取第一条。

```json
{
  "global": {
    "items": [{
      "topic_name": "global",
      "description": "用户日常使用中文，偏好先说结论再按需展开。表格偏好仅观察到一次，仍待确认。",
      "origin_path": "remefs://dream_global/OVERVIEW.md"
    }],
    "total": 1, "total_pages": 1, "page": 1, "range": [1, 1]
  },
  "project": {
    "items": [{
      "project_name": "reme",
      "description": "ReMe 测试报告需列出失败用例。两个失败用例已修复一个，重定向问题仍待复现。",
      "origin_path": "remefs://project/reme/OVERVIEW.md"
    }],
    "total": 1, "total_pages": 1, "page": 1, "range": [1, 1]
  },
  "session": {
    "items": [{
      "harness": "codex",
      "session_id": "abc",
      "working_directories": ["/work/ReMe2", "/work/Axon2", "/work/ReMe3"],
      "project_names": ["reme", "axon"],
      "description": "正在排查 Shell 输出重定向失败。管道测试已通过，重定向问题尚未复现。下一步在空工作区复测并记录路径和权限。",
      "origin_path": "remefs://auto_memory/codex/abc/OVERVIEW.md"
    }],
    "total": 3, "total_pages": 3, "page": 1, "range": [1, 1]
  }
}
```

**按项目找会话时**，用单数参数 `project_name` 筛选。上例的 `abc` 同时关联 `reme` 和 `axon`，即使 `axon` 尚未生成项目概览，也能通过 `list_context(type="session", project_name="axon")` 找到它。只查 `reme` 的项目概览则用 `list_context(type="project", project_name="reme")`。

**按 Harness 分组时**，先筛选，再按组内最近可见活动时间降序，同时间按组名升序。`limit` 和 `total` 按组计，`session_count` 是组内去重后的可见会话数。

```json
{
  "session": {
    "items": [
      {"harness": "codex", "session_count": 1},
      {"harness": "claude_code", "session_count": 2}
    ],
    "total": 2, "total_pages": 1, "page": 1, "range": [1, 2]
  }
}
```

- **分页。** 每次按当前可见结果计数，`total_pages` 为 `total / limit` 向上取整。`range` 从 1 开始，包含两端。空页返回 `items: []` 和 `range: [0, 0]`，保留请求页码和真实总数。活动变化可能改变后续页的位置。
- **命中一个项目就显示整段会话。** 例如 `abc` 关联 `reme` 和 `axon`，只命中 `reme` 也返回完整摘要、入口、三个工作目录和 `["reme", "axon"]`。会话入口和关联项目均不可见时，跳过整条会话，计数和排序也跳过。
- **待整理。** 会话还没生成概览，或入口只有[初始文件头](./agent.md#prepare)时，已获授权的用户看到「待整理」，`origin_path` 为 `null`。已知目录仍可匹配项目。
- **继续阅读。** `description` 足够时直接回答。需要正文时将非空 `origin_path` 交给 [Shell](#shell)，例如 `reme_shell(cmd="cat 'remefs://project/reme/OVERVIEW.md'")`。每次读取重新鉴权。按关键词或标签找记录用 [`reme_search`](#search)，查看项目路径用 [`list_projects`](#list-projects)。

<a id="list-projects"></a>

### 2.2 list_projects

只读查询[项目 Agent 当前加载的映射](./config.md#projects)。每条绑定只有 `project_name` 和 `path`，仅列出调用方有权查看的路径。看项目摘要用 [`list_context(type="project")`](#list-context)。

| 用途 | 参数 | 调用示例 | 返回结果 |
| --- | --- | --- | --- |
| 查看绑定 | 无 | `list_projects()` | 每个可见路径一行，无匹配返回 `[]` |
| 筛选项目 | `project_name` | `list_projects(project_name="reme")` | 返回下方三条绑定 |

按 `reme` 筛选[示例配置](./config.md#projects)，会得到三条路径。

```json
[
  {"project_name": "reme", "path": "/work/ReMe2"},
  {"project_name": "reme", "path": "/work/ReMe3"},
  {"project_name": "reme", "path": "/srv/reme"}
]
```

需要增加、移除或变更路径时，在 `project_context_agent.projects` 修改对应列表后重启服务。工具不改写配置。

<a id="manage-agent"></a>

### 2.3 manage_agent

用 `agent_name` 选择实例。预置的三个名字是 `auto_memory`、`dream_global`、`project_context_agent`。`manage_agent_step` 根据调用身份和权限筛选应用中可管理的 `context_agent` 实例，按 `agent_name` 选中目标后通过 `Ref` 访问该实例。[开关](./agent.md#lifecycle)只影响选定实例。

| 用途 | 参数 | 调用示例 | 返回结果 |
| --- | --- | --- | --- |
| 查看状态 | `action="list"`，可选 `agent_name` | `manage_agent(action="list")` | 每个可见实例的 `agent_name`、`enabled`、`running`、`has_pending` |
| 查看单个实例 | `action="list"`，传 `agent_name` | `manage_agent(action="list", agent_name="dream_global")` | 仅返回该实例状态，不触发执行 |
| 关闭 | `action="disable"`，必填 `agent_name` | `manage_agent(action="disable", agent_name="auto_memory")` | 停止收件和执行，保留历史与积压，返回最新状态 |
| 重新开启 | `action="enable"`，必填 `agent_name` | `manage_agent(action="enable", agent_name="auto_memory")` | 继续处理积压并恢复收件 |

- `enabled` 表示开关，`running` 表示正在执行。`has_pending` 表示收件箱中还有未处理完的输入。重复开关不重置进度。尚未停止时不能报告关闭成功。
- `manage_agent(action="disable", agent_name="project_context_agent")` 会暂停所有项目的整理。只移除某个路径时，修改[项目配置](./config.md#projects)即可。关闭 `dream_global` 会停止新研究和提醒，已提交的提醒保留。
- [插件](./plugin.md#daily)加载后可以控制 `auto_daily`。共享 Watcher 不属于可控实例。目标未知或权限不足时拒绝变更。

<a id="manage-reminder"></a>

### 2.4 manage_reminder

发起任务和接收助手共用一个 Job。服务端绑定身份、角色、权限和 `inbox`。发起方的收件箱取自 `personal_agent_id`，接收方按认证身份确定。查询不改变状态。发起方如何判断提醒时机、去重和撤销，见 [reminder_skill](./skill.md#reminder)。

| 用途 | 参数 | 调用示例 | 返回结果 |
| --- | --- | --- | --- |
| 双方查询 | `action="list"`，可选 `status` | `manage_reminder(action="list", status="pending")` | 发起方只看自己提交的提醒，助手看授权收件箱中的提醒 |
| 发起方新增 | `action="add"`，必填 `message`、`dedup_key` | `manage_reminder(action="add", message={"priority":"P1","title":"ReMe 发布验证有 3 项测试失败","content":"自动重试后仍有 3 项失败，发布已暂停。要重跑这 3 项测试吗？"}, dedup_key="reme-run-42-failed")` | 写入 `ReMeInbox`，返回 `notice_id`，如 `n_007`。同一变化重试复用原 ID |
| 发起方撤销 | `action="cancel"`，必填 `notice_id` | `manage_reminder(action="cancel", notice_id="n_006")` | 仅可撤销自己提交、助手尚未处理且未发出的提醒 |
| 接收助手标记已读 | `action="mark_read"`，必填 `notice_id` | `manage_reminder(action="mark_read", notice_id="n_007")` | 记录助手已处理，重复调用结果一致。[送达与用户已读](./inbox.md#reminders)另记 |

- `status` 可选 `pending`、`read` 或 `cancelled`。接收助手省略时只看有效未读提醒，按优先级、收件时间排序。
- `message` 必填 `priority`、`title`、`content`，可附证据路径数组 `context_refs`，读取时单独鉴权。`dedup_key` 对同一次变化保持不变。
- `P0` 立即尝试提醒，`P1` 等用户空闲时展示，`P2` 定时汇总。均遵守授权与免打扰设置。

<a id="read-inbox"></a>

### 2.5 read_inbox

**三条流程统一返回 `{"items": [...]}`，只有一项也用列表。** [收件箱](./inbox.md#grouping)负责分组，`read_inbox()` 只返回已领取的引用和读取提示，不展开对话或图片，也不执行命令。没有收件批次时不绑定该工具。

例如 [Dream Project 的 A、C 两轮](./agent.md#project-filter)来自同一工作区的两个会话。`batch = reme_read_inbox()` 返回两项，只有第一项有图。

```json
{
  "items": [
    {
      "harness": "codex",
      "session_id": "abc",
      "resource_path": "remefs://resource/codex/abc.jsonl",
      "generation": "g1",
      "turn_id": "A",
      "ranges": [[1, 3]],
      "working_directory": "/work/ReMe2",
      "reme_shell.cmd": "sed -n '1,3p' remefs://resource/codex/abc.jsonl",
      "reme_view_image.path": "remefs://resource/images/ab12.png"
    },
    {
      "harness": "claude_code",
      "session_id": "def",
      "resource_path": "remefs://resource/claude_code/def.jsonl",
      "generation": "g2",
      "turn_id": "C",
      "ranges": [[1, 2]],
      "working_directory": "/work/ReMe2",
      "reme_shell.cmd": "sed -n '1,2p' remefs://resource/claude_code/def.jsonl"
    }
  ]
}
```

- **一项只读一个会话文件、一个工作目录。** `harness`、`session_id` 和 `ranges` 来自[收件引用](./harness_watch.md#delivery)。`working_directory` 是每轮开始时的目录，未知时为 `null`。它不改变 ReMe Shell 的执行目录，也不授予本地文件访问权限。
- **每轮一项或多项，按领取顺序返回。** 单轮消息较多时，按 JSONL 实际字节数在消息之间分段，每段目标上限为 32 KiB 和 Shell 输出上限中的较小值。各段共用 `turn_id`，分别提供读取命令。 `resource_path`、`generation`、`turn_id` 和 `ranges` 一起定位原文。同一轮可以有多个不连续区间，不读取中间的空档。记录结论和拆分详情时一并保留这四项。
- **逐项读取。** 对 `batch["items"]` 中的每个 `item` 调用 `reme_shell(cmd=item["reme_shell.cmd"])`。各条命令只返回本项行号范围内的 JSONL 文本。看第一项的图时调用 `reme_view_image(path=item["reme_view_image.path"])`。点号是字段名的一部分。

`read_inbox()` 没有参数。运行时绑定当前任务和输入，模型不能指定收件箱、批次或条数。原文读取另行授权。

| 场景 | 调用 | 预期结果 |
| --- | --- | --- |
| Auto Memory 同一会话切换目录 | `read_inbox()` | 同一批的各项会话标识一致，每项分别给出目录、行号和命令 |
| Dream-Global 收到 A、B、C、D、E | `read_inbox()` | 按就绪顺序返回，允许跨会话和目录。E 的 `working_directory` 为 `null` |
| Dream Project 的两个目录同属 `reme` | `read_inbox()` | 本批只返回 A、C。D 属于另一个工作目录，另批处理。E 无目录，跳过 |
| 某项没有可读图片 | `read_inbox()` | 只在该项省略 `reme_view_image.path`，其余字段照常返回 |
| 某项有多张可读图片 | `read_inbox()` | 该项 `reme_view_image.path` 返回按出现顺序去重的路径数组，逐张调用 |
| 同一组积压 12 轮 | `read_inbox()` | 分三次执行，分别领取 5、5、2 轮。每批的项数取决于来源和目录 |
| 单轮有 23 行 | `read_inbox()` | 一次领取整轮引用。内容较短时返回 `ranges: [[1,23]]`，较长时拆成多项读取 |
| 普通消息箱收到财联社快讯 | `read_inbox()` | `MessageInbox` 沿用 `items` 列表，逐项保留接入程序提交的原始 dict |
| 同一执行再次调用 | `read_inbox()` | 返回同一批，不消费下一批 |
| 未绑定、已关闭或无权限 | `read_inbox()` | 拒绝读取 |

本批原文用返回的命令逐项读取。模型不能扩大行号范围。采集时的 `omitted_chars` 表示只保存了首尾，不推断缺失内容。Agent 负责读完各段。框架根据 [AgentWrapper 的执行状态](./agent.md#prepare) 确认批次。

### 接入方式

以下示例均以有接收权限的个人助手（PA）查询新提醒。

| 入口 | 查询示例 |
| --- | --- |
| CLI | `reme manage_reminder action=list` |
| MCP | `reme_manage_reminder`，参数 `{"action":"list"}` |
| HTTP | `POST /manage_reminder`，请求体 `{"action":"list"}` |
| Python Client | `client.call_job("manage_reminder", {"action":"list"})` |

#### 外部接入程序与独立执行器

以下操作单独授权，不加入个人助手的模型工具。`HarnessInbox` 仅允许受信任的 Watcher 投递引用。领取引用不自动授予读取全部原文的权限。

| 程序角色 | 操作与参数示例 | 结果 |
| --- | --- | --- |
| MCP 或 SSE 接入程序 | `await inbox.put({"text": "发布会开始"}, source="feed_a", dedup_key="42")` | 只写入绑定的 `MessageInbox` |
| 自建任务执行器 | `refs = await inbox.take()` | 选出待处理的输入，空箱或关闭时返回空列表 |
| 同一执行器 | `await inbox.ack(refs)` | 处理成功后，只移走本批输入 |
