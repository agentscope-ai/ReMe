# Auto Finance

会议从周三改到周五，助手应该更新日程。等正式公告发布，再判断是否提醒。Auto Finance 是 ReMe 的可选插件，定时读取新闻、日历和行情，整理主题笔记，把重要变化发到 `remy` 的收件箱。

`reme-auto-finance` 需要单独安装。只选择 `auto-finance` 时，框架会加载它依赖的 `context-agent`、`context` 和 `file-system`，不会启动本地会话采集或截图。[离线练习](../../docs/zh/plugins/index.md#start)还会关闭定时财经任务。

## 先看一次改期是怎么处理的

在仓库根目录用 Python 3.11+ 安装并验证插件。安装需要联网，测试使用模拟时间和数据，无需模型密钥或行情账号。

```bash
pip install -e ".[core,dev]" -e ./plugins/auto-finance
reme config check 'plugins=["auto-finance"]'
python -m pytest plugins/auto-finance/tests -q \
  -k "schedule_times_and_rescheduled_events or same_source_revision"
```

看到 `2 passed` 表示[两个用例](tests/test_auto_finance.py)都通过了。助手能收到改期后的日期和更正后的快讯，同一版本只收一次。笔记是否写对，还要看模型的实际输出。

| 从哪里看 | 这一层做什么 |
| --- | --- |
| [插件清单](src/reme_auto_finance/plugin.yaml) | `run_auto_finance` 先采集，再让助手处理。`min_items: 1` 表示只有一条新消息也可以处理。 |
| [采集器](src/reme_auto_finance/components/connector.py) | 每个来源各记各的进度。改期消息里，`scheduled_at` 是新的计划日期。 |
| [行情](src/reme_auto_finance/sources/market.py)和[助手](src/reme_auto_finance/components/agent.py) | 把取到的行情和消息一起交给助手。没有新新闻时，行情也可能单独更新。 |
| [默认任务](src/reme_auto_finance/components/agent.yaml) | 告诉模型把预告和结果分开，更新同一件事的笔记，只有符合条件时才提醒。 |

只想练习打包，可以直接看[插件测试与打包](../../docs/zh/plugins/testing.md)。

## 启动 Auto Finance

先停掉[练习服务](../../docs/zh/plugins/index.md#start)，保留 `finance-demo.yaml`。另存以下配置为 `finance-live.yaml`。它会访问真实数据源并将选中的材料发给模型，Codex 和 Claude Code 的会话采集仍然关闭。

在环境变量或项目 `.env` 里设置 `LLM_API_KEY` 和 `LLM_BASE_URL`。默认 Codex 后端需要支持 Responses API 的服务，可用 `LLM_MODEL_NAME` 指定模型。

```yaml
plugins:
  - auto-finance
```

在终端一用新工作区启动服务，保持运行。

```bash
reme start config=finance-live.yaml workspace.root=.reme-shell-demo/finance-live
```

已有继承 `default` 的配置时，把 `auto-finance` 加进原来的 `plugins` 列表，检查会话采集范围后重启。要卸载或停止加载，见[插件管理](../../docs/zh/plugins/index.md)。

## 确认启用和管理任务

终端二使用同一个 Python 环境。先查助手和生效的任务，再看摘要和待处理提醒。

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
reme list_context type=plugin agent_name=auto-finance
reme reminder_inbox action=list status=pending
```

新工作区只会列出 `auto-finance`。检查 `enabled=true`。首次运行前，摘要和提醒可能为空。

需要暂停采集和整理时执行 `reme manage_agent action=disable agent_name=auto-finance`。确认要恢复时，把 `disable` 换成 `enable`。

### 怎么判断运行是否正常

以会议改期为例，查看摘要里是否写了新日期、是否把计划误当成结果。仅改期时，没有提醒很正常。

| 现象 | 检查方法 |
| --- | --- |
| `reme plugin list` 能看到插件，`manage_agent` 看不到 | 前者检查本地安装。确认服务使用同一个 Python 环境，启动时选中了 `auto-finance`，客户端端口正确。模型、工具和 `remy` 收件箱来自 `context-agent` 及其依赖 |
| `enabled=true`，但 `running=false` | 两轮之间通常如此。等到下一个整五分钟，再看服务日志。`run_auto_finance` 是私有定时任务，不会出现在默认服务的公开命令中 |
| 一直没有提醒 | 默认只列出待处理提醒。用 `reme reminder_inbox action=list status=read` 查看已处理记录，用 `reme reminder_inbox action=list status=cancelled` 查看已撤销记录，再用 `get_task` 核对工作区覆盖和触发条件。成功处理也可以保持静默 |
| 数据缺失或积压 | 查看日志中 `Skipping unavailable` 和 `Finance backlog`。行情可以单独失败。积压会分批处理，`has_pending` 表示还有待确认的输入 |

## 采集和存储

`run_auto_finance` 每 5 分钟采集一次，先处理新闻和日程，再结合行情交给助手。插件[直接读取各数据源](src/reme_auto_finance/sources/)并重试临时网络错误。ReMe 负责调度，将消息和采集进度一起写入收件箱。无需启动其他服务。

[新闻采集](src/reme_auto_finance/components/connector.py)与[行情采样](src/reme_auto_finance/sources/market.py)按下表处理，调度时间均为北京时间。首次调度时请求可用来源。金银默认关闭，设置 `FINANCE_METALS_ENABLED=1` 开启实时报价。日线另需在 ReMe 进程环境设置 `GOLD_API_KEY`。每个工作区每小时最多发出 10 次金银历史请求，计入重试。多个工作区共用一个密钥时额度各自统计。

| 来源 | 刷新策略 | 交给 Agent 的内容 |
| --- | --- | --- |
| 财联社 `cls` | 每 5 分钟 | 首次取最近 5 分钟，后续回看 2 分钟，停机后按游标每次追赶最多 1 小时 |
| 美联储 `fed`、中新网财经 `chinanews` | 每 10 分钟 | 新公告、报道及修订 |
| 欧洲央行 `ecb`、CoinDesk `coindesk` | 每 15 分钟 | 新公告、报道及修订 |
| 香港金管局 `hkma` | 每 30 分钟 | 日期精度的公告，`age_seconds` 为空 |
| 国家统计局 `nbs` | 每小时，计划发布前后 10 分钟内每 5 分钟 | 实际发布的统计信息 |
| `nbs_calendar`、`fomc_calendar` | 06:05 | 今天至 7 天后的预告及已关注事件的改期，FOMC 取会议结束日期 |
| BTCUSDT `binance_1min` | 每 5 分钟 | 连续 1,441 个已收盘分钟的 24 小时和 5 分钟涨跌幅，缺数据时跳过 |
| BTCUSDT `binance_daily` | 00:05 刷新已收盘日线，另每轮取今日实时日 K | 昨日收盘相对前日收盘的涨跌幅，以及最新价相对今日开盘的涨跌幅 |
| `wti_daily`、`metals_daily` | 08:05 和 20:05 | WTI 实际报价日与价格，XAU、XAG 上一个 UTC 日的开高低收 |
| `metals_spot` | 每 5 分钟 | 黄金和白银的价格与上游报价时间 |

财联社以外的滚动列表首次只交付最近一小时的新闻，只有日期的保留当天。后续比较同一来源和 ID 的内容变化。滚动列表无法回补已经移出窗口的消息。日历仅表示计划，不能据此推断实际发布时间。

列表暂时缺项时，插件从最后一次看到该条新闻起保留编号和内容摘要一小时，只有日期的保留到北京时间当天结束。首次跳过的历史新闻也会记住。同一编号的内容有变化时会再次交付。日历条目保留到预定日期结束。收件箱超出工作区文件限额时，本页和游标都不提交，留待重试。

某个来源失败时，先保留它的进度，其他来源照常处理。这里有两个地方可能在排队。

- **等着进收件箱。** 假设多个来源合计返回 23 条，采集器先交出 20 条，余下 3 条放在 `backlog` 里。下次先取这 3 条。
- **已经进了收件箱，等助手处理。** 默认每批最多 5 项，还受字节数限制。助手读完并成功处理后，ReMe 才把这一批标为完成。未确认的消息会保留，后续采集也可以继续。

同一次采样的行情能放进一批时会一起投递。例如，2 条新闻和 4 条行情分成 2 条新闻一批、4 条行情一批。行情超过条数或字节限制时，优先把同一品种的报价放在一起。某个品种仍然放不下时才拆分它的报价。本批未收到某项行情时，保留已有结论和采样时间。

同一批最多尝试 3 次，沿用同一份行情。如果只是最后确认失败，就只重试确认。下次运行会重新采样。没有待处理消息、行情也没有刷新时，就不调用模型。

### 切换存储后端

要让整个服务改用 SQLite，在 `finance-live.yaml` 旁新建 `finance.yaml`，继承原配置。

```yaml
extends: finance-live.yaml
components:
  storage:
    finance_db:
      backend: sqlite
  file_system:
    file-system.default:
      refs:
        storage: finance_db
```

停止原服务后，用 `reme start config=finance.yaml workspace.root=.reme-shell-demo/finance-sqlite` 启动。各工作区的数据彼此独立。

## 默认任务如何判断

`get_task` 返回的 `source` 为 `default` 时使用[内置任务](src/reme_auto_finance/components/agent.yaml)，为 `workspace` 时使用工作区里的 `TASK.md`。要改阈值，把当前任务全文保存为本机的 `finance.md`，保留其他规则和占位符。`{memory_dir}`、`{path}`、`{agent_name}` 分别指记忆目录、摘要路径和插件实例名。

在终端二提交完整任务，下个批次生效。

```bash
reme manage_agent action=update_task agent_name=auto-finance < finance.md
```

要恢复内置任务，先备份自定义内容，再用 `reme manage_agent action=reset_task agent_name=auto-finance` 删除工作区里的覆盖文件。

### 默认提醒条件

内置任务要求模型用中文整理笔记。记录和提醒分开判断，符合以下条件时才考虑发送 P1 提醒，注明时间和来源。

| 来源 | 触发条件 | 不触发的例子 |
| --- | --- | --- |
| 重大金融事件 | 已确认、广泛影响市场的大事 | 降息预期、常规财报、行情评论 |
| 重要 AI 事件 | 已确认、改变整个行业的大事 | 产品预告、榜单变化、常规升级 |
| BTCUSDT 日 K | 按北京时间计算，最新价相对当日开盘价的涨跌幅绝对值严格超过 5% | 恰好涨跌 5%、当天再次越线、新闻中的价格 |

[助手](src/reme_auto_finance/components/agent.py)按首次发布时间算 `age_seconds`。新闻须满足 `0 ≤ age_seconds ≤ 3600`，更正不会重置时效。日程、只有日期的公告、已收盘行情和金银快照只作背景。

发送前，模型应通过 `reminder_inbox(action="list", include_read_hours=24)` 核对待处理和最近 24 小时已处理的提醒。同一事件换来源不重发，BTC 按北京时间每天最多提醒一次，即使反向越线也跳过。这些规则靠模型判断，系统只拦截相同内容的重试。进入收件箱后，送达和已读另看回执。

## 工作区文件

| 路径 | 用途 |
| --- | --- |
| `remefs://plugin/auto-finance/SUMMARY.md` | 用 `reme list_context type=plugin agent_name=auto-finance` 读取的摘要，主题笔记在同一目录 |
| `remefs://agents/plugin/auto-finance/TASK.md` | 可选的自定义任务，由 `update_task` 保存，`reset_task` 删除 |
| `remefs://agents/plugin/auto-finance/agent.json` | 首次切换开关后保存 `enabled` |
| `remefs://agents/plugin/auto-finance/inbox.json` | 各来源游标、待确认消息及剩余队列、1,441 个分钟收盘价、日线摘要和金银请求计数 |
| `remefs://agents/remy/inbox.json` | 待处理的提醒 |
| `remefs://agents/remy/archive/*.jsonl` | 已处理或已撤销的提醒及后续回执 |
