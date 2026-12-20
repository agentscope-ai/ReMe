# Finance Watch

Finance Watch 是 ReMe 的可选插件，默认关闭。它跟踪新闻、发布日历、BTC、WTI 和金银行情，整理金融笔记，并将符合条件的提醒写入 `remy` 的个人收件箱。

## 安装和启用

先安装当前工作区的 ReMe 和匹配的引擎。插件依赖 `finance-mcp>=0.2.2,<0.3` 中的新闻和行情组件。使用包含该接口的同级源码，在 ReMe 根目录运行以下命令。

```bash
python -m pip install -e ../finance-mcp -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
```

把 `finance-watch` 加到宿主配置的 `plugins` 列表中，重启 ReMe 即可启用。插件沿用宿主的文件系统和模型。每 5 分钟，金融 Agent 一次读取最多 20 条新闻或日程变化和一组行情摘要，根据当前任务决定是否记笔记、是否提醒。

如需用 `manage_agent` 查看、修改任务或切换启停状态，在授权名单中加入 `finance_watch`。下面以默认配置为例。列表会整体替换，请保留已有的插件和 Agent。

```yaml
plugins: [finance-watch]
jobs:
  manage_agent:
    steps:
      - backend: manage_agent_step
        agent_names: [auto_memory, dream_global, project_context_agent, finance_watch]
```

```bash
reme manage_agent action=disable agent_name=finance_watch
reme manage_agent action=enable agent_name=finance_watch
```

## 采集和存储

ReMe 的[私有任务](src/reme_finance_watch/plugin.yaml) `run_finance_watch` 每 5 分钟运行一次。插件从 `finance_mcp.components.news` 导入 `cls` 和 `rolling`，从 `finance_mcp.components.market` 导入 `binance` 和 `commodities`，在内存中获取并校验数据。采集频率、游标、重试、行情摘要和记忆均由 ReMe 管理。无需运行 Finance MCP 服务或定时任务，也不读取其工作区。

[新闻采集](src/reme_finance_watch/connector.py)与[行情采样](src/reme_finance_watch/market.py)按下表处理，调度时间均为北京时间。首次运行立即请求可用来源。金银默认关闭，设置 `FINANCE_METALS_ENABLED=1` 开启实时报价。日线另需在 ReMe 进程环境设置 `GOLD_API_KEY`。每个工作区每小时最多发出 10 次金银历史请求，计入重试。多个工作区共用一个密钥时额度各自统计。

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

每个来源失败时保留自己的进度，其他来源照常处理。待处理页、剩余消息和来源位置在 ReMe 的 `MessageInbox` 一起提交。处理成功且读取过本批才确认，失败或中断时下一轮先重试原消息，再取新消息。行情则每轮重新采样，同一轮内重复读取结果固定。没有待处理消息、行情也未刷新时跳过模型调用。

升级时，插件会在原收件箱中迁移旧版 `finance_cls` 的采集位置和未读消息。若要继续使用 `dream_global/finance/` 下的旧笔记，请将宿主的 `global_dir` 设为 `dream_global`，该设置会影响所有全局记忆。

### 切换存储后端

插件使用宿主 `file_system.default`，所有路径都是 `remefs://` 逻辑路径。已有自定义后端时沿用宿主配置。若要在一个新工作区用 SQLite，可在上面的配置中加入以下内容。

```yaml
components:
  storage:
    watch_db:
      backend: sqlite
  file_system:
    default:
      storage: watch_db
```

该配置会切换宿主默认文件系统，旧工作区不会自动迁移。插件不直接创建 SQLite 表或本地行情档案。

## 默认任务如何判断

每轮优先读取 `remefs://agents/finance_watch/TASK.md`。文件不存在时直接使用插件的[内置任务](src/reme_finance_watch/agent.yaml)，升级后重启即可使用新版。启动、查看和切换开关都不会创建任务文件。

用 `reme manage_agent action=get_task agent_name=finance_watch` 查看生效的任务。`source=default` 表示内置任务，`source=workspace` 表示使用工作区文件。只改阈值时，保留其余规则并提交修改后的完整任务。将完整正文保存到本机 `finance.md` 后执行

```bash
reme manage_agent action=update_task agent_name=finance_watch < finance.md
```

下个批次生效。旧版本自动生成的文件也会优先使用。确认不再需要其中的内容后，用 `reme manage_agent action=reset_task agent_name=finance_watch` 删除该文件，恢复跟随插件更新。

`record-skill` 指导模型维护有效结论、来源和未决影响，清理过时内容。正文用 `apply_patch`，摘要用 `update_frontmatter`，Shell 只读。允许只记录、只提醒、两者都做或保持静默。

以下是默认任务的提醒规则。

| 来源 | 触发条件 | 不触发的例子 |
| --- | --- | --- |
| 重大金融事件 | 正式决定或已确认的事实，广泛影响资金成本、交易规则或系统性风险 | 降息预期、常规财报、行情评论 |
| 重要 AI 事件 | 已发布的重大能力或成本突破，或已生效且影响整个行业的监管、算力限制 | 产品预告、榜单变化、常规升级 |
| BTCUSDT 日 K | 按北京时间计算，最新价相对当日开盘价的涨跌幅绝对值严格超过 5% | 恰好涨跌 5%、当天再次越线、新闻中的价格 |

[采集代码](src/reme_finance_watch/connector.py) 只提供数据和发布时间距今的秒数 `age_seconds`。没有精确发布时间的公告、日程、已收盘行情和金银快照默认只作背景。默认任务要求仅对最近一小时内的重大新闻提醒，新闻的修改时间不重置时效。价格快讯和提及 BTC 的重大政策新闻由模型区分。

Agent 按 `reminder_skill` 先查历史，再通过 `manage_reminder` 直接提交。收件箱按来源和 `dedup_key` 去重。相同事件需要沿用同一键，提示词的业务判断可能出错。提交成功表示进入收件箱，送达和已读另看回执。

## 工作区文件

| 路径 | 用途 |
| --- | --- |
| `remefs://global/finance/OVERVIEW.md` | 金融笔记和摘要 |
| `remefs://agents/finance_watch/TASK.md` | 可选的自定义任务，由 `update_task` 保存，`reset_task` 删除 |
| `remefs://agents/finance_watch/control.json` | 首次切换开关后保存启停状态 |
| `remefs://agents/finance_watch/inbox.json` | 各来源游标、待确认消息及剩余队列、1,441 个分钟收盘价、日线摘要和金银请求计数 |
| `remefs://agents/remy/inbox/n_<hash>.json` | 每条提醒的内容和处理状态 |
