# Plugin · 给 Context Layer 增加自己的流程

ReMe 用 Python 包注册组件、Step 和默认配置。[Finance Watch](#finance) 是已实现的金融插件，包含[最终目录](#finance-layout)和[启用方法](#finance-enable)。[Auto Daily](#daily) 是组合对话和截图的设计示例。

<a id="finance"></a>

## 金融插件 Finance Watch

两个 Connector 共用一个金融 Agent。财联社提供新闻，币安提供 BTCUSDT 当日日 K。Agent 用 [record-skill](./skill.md) 维护一份金融笔记，只有下面三类事件可以写入个人提醒箱。

| 类别 | 提醒条件 | 静默的例子 |
| --- | --- | --- |
| 重大金融事件 | 财联社已报道的正式决定或事实，广泛影响资金成本、市场规则或系统性风险 | 降息预期、普通财报、行情评论 |
| 重要 AI 事件 | 已发布的重大能力或成本突破，或影响整个行业的正式监管、算力限制 | 产品预告、榜单、常规版本升级 |
| BTC 日涨跌 | 北京时间当天的日 K，`abs(close / open - 1) > 0.05` | 恰好涨跌 5%、当天第二次越线、新闻里的 BTC 报价 |

例如日开盘价为 100，最新价为 105 时不提醒，升到 105.01 才提醒。同一天即使又跌到 94，也只保留第一次提醒。北京时间次日零点重新计算。日 K 尚未收盘，`close` 是查询时的最新价。每分钟取样一次，两个采样点之间短暂越线又回落可能错过。

### 主题、任务和技能如何分工

[插件配置](../../plugins/finance-watch/src/reme_finance_watch/plugin.yaml) 把 `topic_name` 设为 `finance`。笔记写入 `remefs://dream_global/finance/OVERVIEW.md`。自定义主题由插件按路径访问，`list_context` 仍然只列会话、项目和预置的全局记录。

- **任务**由 [agent.yaml](../../plugins/finance-watch/src/reme_finance_watch/agent.yaml) 的 `task_topic` 和 `task_topic_zh` 提供。两者共用金融插件的中文任务。首次启动写入 `remefs://agents/finance_watch/TASK.md`，以后保留用户修改。未提供模板时，默认创建空任务文件。
- **记录**只使用 `skills: [record-skill]`，负责合并笔记和更新入口摘要。
- **提醒**由插件的事件规则和 [FinanceAgent](../../plugins/finance-watch/src/reme_finance_watch/agent.py) 处理。模型只能提议新闻提醒，不能直接提交。`dream_global` 使用的 `reminder_skill` 和 `manage_reminder` 没有授予金融插件的模型。

### 从采集到提醒

```text
collect_finance_cls → ClsConnector.fetch ──┐
                                          ├→ MessageInbox → run_finance_watch → FinanceAgent
collect_finance_btc → BtcConnector.fetch ──┘                                     ├→ 更新金融笔记
                                                                                  └→ 命中规则才写 ReMeInbox
```

- **核心负责收件。** [BaseConnector](../../reme/components/connector/base.py) 保留 `fetch(request) → Page | None`。在 [collect_connector_step](../../reme/steps/connector/collection.py) 指定 `inbox`，就把一页消息和新游标一起写入 [MessageInbox](../../reme/components/inbox/message.py)。每个来源最多保留一个未确认批次。重启先处理积压，确认后释放正文。[ScreenCaptureConnector](../../reme/components/connector/snapshot.py) 把发生变化的画面保存到 `remefs://resource/screenshots/<sha256>.png`，所有图片写完才覆盖同目录的 `cursor.json`。独立截图默认关闭。金融插件不订阅截图或 Harness 对话。
- **插件负责取数。** [两个 Connector](../../plugins/finance-watch/src/reme_finance_watch/connector.py) 直接调用 `finance_mcp.steps` 的 Python 方法，无需启动另一套服务。每 5 分钟调用 `ClsNewsDownloadStep.download()`，每批最多 20 条，用快讯 ID 和修改时间识别修订，向前重查 2 分钟。停机后最多回看 1 小时。每分钟调用 `BinanceKlinesDownloadStep.download_daily("BTCUSDT")`，只取一根 UTC+8 日 K，当天触发后停止取价。
- **Agent 负责整理。** [任务模板](../../plugins/finance-watch/src/reme_finance_watch/agent.yaml) 要求先读笔记，合并同一事件，删除过期预测和旧报价，保留手写内容、仍有效的结论和原文链接。跨日且没有新快讯时也会安排一次整理。清理依据内容判断，没有统一按天删除文件的规则。
- **代码约束提醒。** [FinanceAgent](../../plugins/finance-watch/src/reme_finance_watch/agent.py) 在准备阶段核对 BTC 日涨跌，价格判断无需模型。新闻由模型判断重要性。插件只要求模型返回候选提醒 `alerts`。代码只接受本批、近一小时内、已确认且影响广泛的两类新闻。含 BTC、比特币或 Bitcoin 的快讯不走新闻提醒。模型没有通用提醒工具。

### 为什么删掉旧笔记也不会重发

1. **新闻按事件去重。** 同一事件沿用「首次发生日期、主体、动作及对象」组成的事件键。同一快讯修订沿用原键，金融和 AI 共用键。最近 128 个事件各保留至多 32 个关联快讯 ID。不同 ID、不同表述是否属于同一事件仍需模型判断，存疑时要求静默。
2. **BTC 按交易对和日期去重。** 例如 `btc:BTCUSDT:2026-06-01`。新闻键形如 `event:2026-06-01|某央行|下调政策利率`。两类都固定使用 `source=finance_watch`。去重依据独立于 Markdown。
3. **先记决定，再确认输入。** 新闻提醒写入失败时保留待发内容，下轮重试。超过一小时的旧闻不再补发。[ReMeInbox](../../reme/components/inbox/reme_inbox.py) 按来源和键只创建一条提醒，重试不会再次唤醒接收方。写入状态为 `pending`，实际送达和已读由渠道回执确认。提醒历史会随真实提醒数量增加。

<a id="finance-layout"></a>

### 最终目录

```text
reme/components/connector/
├── __init__.py
├── base.py                            # FetchRequest(cursor, limit) → Page(items, next_cursor)
├── snapshot.py                        # 截图、比较每块屏幕的摘要、保存 PNG
└── harness/                           # Rust Watcher，直接按会话投递
    ├── __init__.py
    ├── base.py
    ├── codex.py
    ├── claude_code.py
    ├── journal.py
    ├── redaction.py
    └── sessions.py

plugins/finance-watch/
├── pyproject.toml                     # reme.plugins 入口 finance-watch
├── README.md
├── src/reme_finance_watch/
│   ├── __init__.py
│   ├── plugin.yaml                    # 注册组件和三个私有定时 Job
│   ├── connector.py                   # ClsConnector、BtcConnector
│   ├── agent.py                       # 判断、去重、失败重试
│   └── agent.yaml                     # TASK.md 初始内容和每批指令
└── tests/test_finance_watch.py

remefs://
├── dream_global/finance/OVERVIEW.md   # 笔记，内容多时再按主题拆分
└── agents/
    ├── finance_watch/
    │   ├── TASK.md                    # 已有文件不会被覆盖
    │   ├── control.json               # 首次切换开关后生成
    │   └── inbox.json                 # 两个游标、未处理页、近期事件键和未完成的提醒
    └── remy/inbox/n_<hash>.json       # 每条实际创建的提醒一份
```

<a id="finance-enable"></a>

### 安装和启用

使用本仓库对应的 ReMe 及其引擎。插件依赖 `finance-mcp>=0.2.1,<0.3`，0.2.0 只有分钟线。新版本发布前，两个仓库位于同一父目录时可在 ReMe2 根目录本地安装。

```bash
python -m pip install -e ../finance-mcp -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
```

将 `finance-watch` 加入宿主的 `plugins` 列表。若需要用 `manage_agent` 暂停或重开，在宿主授权名单中追加 `finance_watch`。列表配置会整体替换，下面以默认应用为例。

```yaml
plugins: [finance-watch]
jobs:
  manage_agent:
    steps:
      - backend: manage_agent_step
        agent_names: [auto_memory, dream_global, project_context_agent, finance_watch]
```

安装不会自动启用。启用后沿用宿主的模型、文件系统和个人提醒箱。插件无需财联社或币安账户。已有的 `auto-fin` 主题研究插件保持独立。

<a id="daily"></a>

## 1. 设计示例 Auto Daily

插件把当天的 Harness 对话和获授权的独立截图整理为 `remefs://{daily_dir}/YYYYMMDD.md`。例如用 `reme_shell(cmd="cat 'remefs://daily/20240101.md'")` 查看当天总结。没有截图授权时只根据对话写日记。

```text
共享 Harness Watcher → HarnessInbox → read_inbox() → shell 按行读原文 ───┐
独立截图 MCP → 插件 Connector → 本批截图引用 → daily_screens() ──────────┴→ Auto Daily → 20240101.md
```

| 想定制什么 | 复用已有能力 | 什么时候自己写 |
| --- | --- | --- |
| 来源 | 订阅已有 [Harness Watcher](./harness_watch.md)，原文只保存一次 | 新来源实现 `BaseConnector.fetch`。普通事件交给 `MessageInbox`，截图由插件单独管理 |
| Agent | 新增 `context_agent` 实例，选 `backend: base`，绑定 Inbox、`TASK.md` 和 Job | 需要合并多种来源时再写专用后端，如 `DailyAgent` |
| 工具 | 在 `job_tools` 选择获准使用的原始 Job 名 | 新能力实现 Step 并注册 Job，如 `daily_screens` |
| 技能 | `skills` 按名称选择[内置技能](./skill.md) | 插件专用的写作规则放在自己的 `TASK.md` 中 |

<a id="package"></a>

## 2. 插件放在哪里

```text
plugins/auto-daily/
├── pyproject.toml
└── src/reme_auto_daily/
    ├── __init__.py
    ├── plugin.yaml
    ├── connector.py                   # 屏幕截图来源
    ├── agent.py                       # 合并两种输入，按日期更新
    ├── steps/
    │   ├── __init__.py
    │   └── screens/
    │       ├── __init__.py
    │       └── read.py                # DailyScreensStep，读取本批已授权截图
    └── TASK.md                       # 日记任务和写作规则
```

插件沿用[按功能组织 Step](./code.md#step-layout) 的方式，在自己的 `steps/screens/` 下实现截图工具。`plugin.yaml` 的 `backends` 直接指向实现类，宿主加载插件时完成注册。

在 `pyproject.toml` 声明包入口，并把清单和任务模板打入 wheel。下面使用 setuptools。

```toml
[project.entry-points."reme.plugins"]
auto-daily = "reme_auto_daily"

[tool.setuptools.package-data]
reme_auto_daily = ["plugin.yaml", "TASK.md"]
```

<a id="config"></a>

## 3. 注册 Agent，选择工具和技能

`plugin.yaml` 只使用 `backends` 和 `application_defaults`。下面是目标清单。`daily_agent` 和 `daily_screens_step` 由插件实现，`harness` 和 `run_context_agent_step` 等依赖核心实现。

```yaml
backends:
  daily_screen_refs: reme_auto_daily.connector:DailyScreensConnector
  daily_agent: reme_auto_daily.agent:DailyAgent
  daily_screens_step: reme_auto_daily.steps.screens.read:DailyScreensStep
application_defaults:
  components:
    connector:
      daily_screens: {backend: daily_screen_refs}
    inbox:
      auto_daily: {backend: harness}
    context_agent:
      auto_daily:
        backend: daily_agent
        agent_wrapper: default
        screen_connector: daily_screens
        job_tools: [read_inbox, daily_screens, shell, view_image, python, list_tags, update_frontmatter, search, traverse]
        skills: [index-skill]
  jobs:
    daily_screens:
      backend: base
      description: 读取当前日记任务获准使用的截图
      parameters: {type: object, properties: {}, additionalProperties: false}
      steps:
        - {backend: daily_screens_step, context_agent: auto_daily}
    run_auto_daily:
      backend: cron
      cron: "*/30 * * * *"
      steps:
        - {backend: run_context_agent_step, context_agent: auto_daily}
```

**只改某个 Agent 的工具或技能时**，在宿主的 `components.context_agent.<实例名>` 下设置完整的 `job_tools` 和 `skills` 列表即可。例如只读核对对话的任务可选 `[read_inbox, shell, search]`，并限制为只读权限。复用原有 Job 和技能无需再写 Connector 或 Step。任务需要保存结果时，再授予指定目录的写权限和相应工具。

**宿主显式启用。** 在[核心配置](./config.md#config)上合并下列片段。插件默认值优先级低于应用配置，列表会整体替换。保留原有插件和收件人，仅给选定的 Watcher 增加 `auto_daily`。这里假设原先未启用其他插件。

```yaml
plugins: [auto-daily]
components:
  connector:
    local_codex:
      agent_names: [auto_memory, dream_global, project_context_agent, auto_daily]
    local_claude:
      agent_names: [auto_memory, dream_global, project_context_agent, auto_daily]
```

**两路输入独立检查。** `run_auto_daily` 使用 [`run_context_agent_step`](./agent.md#prepare)。`DailyAgent.prepare()` 负责领取输入，分别检查已就绪的对话和授权截图。任一路有新材料就固定本批范围和日期文件路径。日记按日期写入，无需创建 `OVERVIEW.md`。示例中的 `group_by: []` 允许跨会话取对话。日记 Agent 遍历 [`read_inbox()` 返回的 `items`](./tool.md#read-inbox)，逐项用 `reme_shell.cmd` 读原文，按需用 `reme_view_image.path` 看附件。独立截图只走 `daily_screens`。按日期保存结果后，分别确认这次处理的轮次和截图引用。

截图 MCP 的连接和读取权限由宿主另行授予。`screen_connector` 是插件后端的参数。未授权时跳过截图采集，从本次工具列表移除 `daily_screens`。内置三个 Agent 均不得访问独立截图、其引用和日记内容。仅安装插件不会改变订阅或启动任务。

<a id="connector"></a>

## 4. 自己写 Connector

[基类](../../reme/components/connector/base.py)只有一个必需方法 `fetch(request)`。输入只含上次的 `cursor` 和本次的 `limit`。没有变化时返回 `None`。只需推进游标时返回 `Page([], next_cursor)`。普通消息用字典表示，交给收件箱的内容必须能写成 JSON。

下例是 Auto Daily 的截图引用设计。插件用 `bind()` 绑定授权的 `source`，`list_refs` 由这个来源提供。图片按需读取，引用中不保存凭证。

```python
from reme.components.connector import BaseConnector, Page


class DailyScreensConnector(BaseConnector):
    async def fetch(self, request):
        rows, cursor = await self.source.list_refs(request.cursor, request.limit)
        if not rows and cursor == request.cursor:
            return None
        items = [{"id": row["id"], "captured_at": row["captured_at"]} for row in rows]
        return Page(items, cursor)
```

独立采集的引用可以使用专用 `MessageInbox` 存放。准备时检查实例开关、来源授权和待处理引用，日记写入后再确认本批。失败时保留引用，重启后继续。通用文件工具、索引和下载入口都要隔离[私有引用](./workspace.md#plugin-files)。

<a id="tool"></a>

## 5. 给 Agent 增加一个工具

`daily_screens` 由 `DailyScreensStep` 处理。Step 通过 `Ref` 取得指定实例，检查当前实例已开启且有权限后，只读取这次固定的截图。`job_tools` 用原始 Job 名。运行时还要检查 `enabled`、`enable_serve`、`service.jobs` 与本次调用范围的交集。即便直接调用 Job，没有可信的执行绑定也必须拒绝。

| 参数 | 类型 | 来源 | 必填 | 用途 |
| --- | --- | --- | --- | --- |
| 公开参数 | 无 | 模型 | 无 | 调用 `daily_screens()`，不能指定任意时间、路径或设备 |
| `context_agent` | 组件引用 | Step 配置 | 是 | 固定为 `auto_daily` |
| 本批截图引用和来源权限 | 引用列表、授权 | 服务端绑定 | 是 | 只取已分配且当前仍可读的截图 |

| 场景 | 调用示例 | 预期结果 |
| --- | --- | --- |
| 已授权的日记任务 | `daily_screens()` | 返回本批可读的图片、拍摄时间与来源标识。重复读取不换批 |
| 尝试指定其他日期 | `daily_screens(date="20240102")` | 拒绝未声明的参数 |
| 其他 Agent、关闭后仍在运行的旧任务 | `daily_screens()` | 拒绝访问，不能推进处理进度 |

<a id="skill"></a>

## 6. 复用内置技能，补充任务要求

在 `skills` 中填写 `[index-skill]`，按应用语言加载[标签和链接规则](./skill.md#index-skill)。工具权限由 `job_tools` 单独授予。

插件初始化时只补齐缺失的 [`remefs://agents/auto_daily/TASK.md`](./workspace.md#plugin-files)。把目标和日记写法一起放进任务说明。例如「每天整理工作进展，默认静默，不创建待办或发送提醒」，再补充以下规则。

- 按应用 `timezone` 换算轮次完成时间和截图拍摄时间。迟到的材料更新原日期，日期无法确认时保留待核实标记。
- 先读当天文件，按事项合并重复证据。截图只能证明画面中可见的事实，省略账号、无关窗口和原图。无新事实不建空文件。
- 每天只写 `remefs://{daily_dir}/YYYYMMDD.md`，按日期串行更新，带 `expected_version` 保留手写内容。涉及多天时全部保存后再确认输入。

例如 `remefs://daily/20240101.md` 可写成下面这样。

```markdown
---
description: ReMe 管道测试通过，仍有一个重定向用例待复现
memory_tags: [reme, shell]
---

# 2024-01-01 工作总结

## 今天完成
- ReMe 在空工作区验证了 Shell 管道，两个失败用例修复了一个。

## 还在做
- 输出重定向仍报错，尚未确认是权限问题还是目标路径问题。

## 下一步
- 用同一版本复现剩下的失败用例，记录实际路径和错误信息。

## 依据
- codex/abc 第 8 轮报告验证结果，claude_code/xyz 第 3 轮复核。
- 16:20 的测试面板仍显示一项失败。截图只用于核对数量。
```

## 7. Auto Daily 验收

1. 不启用插件时，核心仅有三条预置流程，`daily_dir` 仍可手动读写。启用后按示例每 30 分钟检查一次，周期可配置。
2. 只有对话时照常写日记。只有截图时不绑定 `read_inbox`，也不确认 Harness 批次。两种输入都没有时跳过。读取失败的来源保留进度。
3. 用 `manage_agent(action="disable", agent_name="auto_daily")` 同时停止收件、拉取截图和执行。重开后继续处理积压并恢复收件。移除插件时同步移除其订阅，保留历史日记。
4. 用模拟 MCP 测试分页、中断重试、权限撤销和跨午夜归档。验证 Dream-Global 无法通过搜索、链接或 Shell 间接读取截图。插件完成后再用 `reme plugins validate ./plugins/auto-daily` 校验包和清单，并在独立应用中验证注册隔离。
