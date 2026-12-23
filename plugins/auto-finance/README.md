# Auto Finance

假设你一直关注一场会议。昨天的日历说周三开，今天改到了周五。你希望助手记住新的日期，但不用收到一条“会议已经作出决定”的提醒。等正式公告出来，再判断它会不会影响你关心的事。

Auto Finance 是 ReMe 的可选插件。它定时读取新闻、日历和行情，整理主题笔记，需要提醒时把消息放进 `remy` 的收件箱。安装插件后，还要在启动时选中它。

## 先看一次改期是怎么处理的

从仓库根目录开始，使用独立的 Python 3.11+ 环境。下面的测试用模拟时钟和数据，不需要行情账号或模型密钥。安装依赖需要联网，无需单独启动 Finance MCP。

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
reme plugins validate auto-finance
python -m pytest plugins/auto-finance/tests -q \
  -k "schedule_times_and_rescheduled_events or same_source_revision"
```

看到 `2 passed`，说明[两项测试](tests/test_auto_finance.py)都通过了。第一项把同一场会议改期，检查助手收到的新日期。第二项让同一条快讯重复出现，再发更正，检查旧版本不会重复交给助手，更正也没有被过滤。

| 从哪里看 | 这一层做什么 |
| --- | --- |
| [插件清单](src/reme_auto_finance/plugin.yaml) | `run_auto_finance` 先采集，再让助手处理。`min_items: 1` 表示只有一条新消息也可以处理。 |
| [采集器](src/reme_auto_finance/connector.py) | 每个来源各记各的进度。改期消息里，`scheduled_at` 是新的计划日期。 |
| [行情](src/reme_auto_finance/market.py)和[助手](src/reme_auto_finance/agent.py) | 把取到的行情和消息一起交给助手。没有新新闻时，行情也可能单独更新。 |
| [默认任务](src/reme_auto_finance/agent.yaml) | 告诉模型把预告和结果分开，更新同一件事的笔记，只有符合条件时才提醒。 |

**测试能证明新日期送到了助手手里。** 模型会不会把旧日期改对，要看实际生成的笔记。只想练习打包，可以在这里转到[插件测试与打包](../../docs/zh/plugins/testing.md)。

## 启动 Auto Finance

如果你刚跑完[第一个插件](../../docs/zh/plugins/index.md#start)，请先停掉练习服务，保留 `finance-demo.yaml`。下面另建 `finance-live.yaml`。两份配置都关闭聊天采集，只有下面这份会定时访问真实数据源。

> 从旧版 `finance-watch` 升级时，请先停止服务并备份工作区。把配置中的插件名改为 `auto-finance`，将 Agent 名 `finance_watch` 改为 `auto-finance`。新 Agent 使用独立的任务、启用状态和收件箱，旧状态不会自动迁移。重启前请核对自定义任务和暂停设置，避免重复采集或提醒。

要试真实数据，先在环境变量或项目 `.env` 设置 `LLM_API_KEY` 和 `LLM_BASE_URL`。默认 Codex 后端需要支持 Responses API 的服务，可用 `LLM_MODEL_NAME` 选择模型。只运行服务时，安装命令里的 `[core,dev]` 可以换成 `[core]`。

将下面的配置保存为 `finance-live.yaml`。服务会把选中的材料发给模型。第一次请用新工作区，避免处理旧消息。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
```

在终端一启动服务，保持运行。已在用默认端口时，先停掉原来的服务或换端口。

```bash
reme start config=finance-live.yaml workspace_dir=.reme-shell-demo/finance-live
```

如果也希望采集本机 Codex 和 Claude Code 的新会话，可以改用 `reme start 'plugins=["auto-finance"]'`。默认预设会将选中的会话内容发给模型。

## 确认启用和管理任务

在同一 Python 环境的第二个终端运行以下命令。插件和 Agent 同名，都用 `auto-finance`。

```bash
reme manage_agent action=list
reme manage_agent action=get_task agent_name=auto-finance
reme list_context type=plugin agent_name=auto-finance
reme manage_reminder action=list status=pending
```

列表中应有 `auto-finance` 和三个内置 Agent。首次启用时 `enabled` 为 `true`。任务每 5 分钟运行一次，等待下一轮时 `running` 为 `false`。

暂停采集和整理后，Agent 仍在列表中。恢复时使用同一个名称。

```bash
reme manage_agent action=disable agent_name=auto-finance
reme manage_agent action=enable agent_name=auto-finance
```

已有自定义配置时，在继承 `default` 的 YAML 中把 `auto-finance` 加到现有 `plugins` 列表，保留其他插件并重启。`manage_agent` 自动发现当前应用的全部 Context Agent，无需修改 Step。要停止加载插件，先从启动参数或配置中移除它并重启。

### 怎么判断运行是否正常

先看 `get_task` 确认助手按什么规则做事，再看 `list_context` 里的摘要。刚启动时可能还没有内容。拿改期举例，过一轮后可以检查摘要有没有区分计划和结果。没有待处理提醒，也可能只是这次变化不值得打扰你。

| 现象 | 检查方法 |
| --- | --- |
| `reme plugins list` 能看到插件，`manage_agent` 看不到 | 前者检查本地安装。确认服务使用同一个 Python 环境，启动时选中了 `auto-finance`，客户端端口正确。插件需要 `default` 提供的模型、工具和 `remy` 收件箱 |
| `enabled=true`，但 `running=false` | 两轮之间通常如此。等到下一个整五分钟，再看服务日志。`run_auto_finance` 是私有定时任务，不会出现在默认服务的公开命令中 |
| 一直没有提醒 | 默认只列出待处理提醒。用 `reme manage_reminder action=list status=read` 查看已处理记录，用 `reme manage_reminder action=list status=cancelled` 查看已撤销记录，再用 `get_task` 核对工作区覆盖和触发条件。成功处理也可以保持静默 |
| 数据缺失或积压 | 查看日志中 `Skipping unavailable` 和 `Finance backlog`。行情可以单独失败。积压会分批处理，`has_pending` 表示还有待确认的输入 |

## 采集和存储

ReMe 的[私有任务](src/reme_auto_finance/plugin.yaml) `run_auto_finance` 每 5 分钟运行一次，每次采集最多向收件箱放入 20 条新闻或日程变化，并结合行情摘要决定是否记笔记、发提醒。插件从 `finance_mcp.components.news` 导入 `cls` 和 `rolling`，从 `finance_mcp.components.market` 导入 `binance` 和 `commodities`，在内存中获取并校验数据。采集频率、游标、重试、行情摘要和记忆均由 ReMe 管理，插件不会读取 Finance MCP 的工作区。

[新闻采集](src/reme_auto_finance/connector.py)与[行情采样](src/reme_auto_finance/market.py)按下表处理，调度时间均为北京时间。首次调度时请求可用来源。金银默认关闭，设置 `FINANCE_METALS_ENABLED=1` 开启实时报价。日线另需在 ReMe 进程环境设置 `GOLD_API_KEY`。每个工作区每小时最多发出 10 次金银历史请求，计入重试。多个工作区共用一个密钥时额度各自统计。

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

某个来源失败时，先保留它的进度，其他来源照常处理。这里有两个地方可能在排队。

- **等着进收件箱。** 假设多个来源合计返回 23 条，采集器先交出 20 条，余下 3 条放在 `backlog` 里。下次先取这 3 条。
- **已经进了收件箱，等助手处理。** 默认每批最多 5 项，还受字节数限制。助手读完并成功处理后，ReMe 才把这一批标为完成。未确认的消息会保留，后续采集也可以继续。

同一批最多尝试 3 次，沿用同一份行情。如果只是最后确认失败，就只重试确认。下次运行会重新采样。没有待处理消息、行情也没有刷新时，就不调用模型。

### 切换存储后端

插件使用宿主 `file_system.default`，所有路径都是 `remefs://` 逻辑路径。已有自定义后端时沿用宿主配置。若要在新工作区使用 SQLite，可将以下内容保存为 `finance.yaml`。

```yaml
extends: default
plugins: [auto-finance]
jobs:
  watch_codex: {enabled: false}
  watch_claude: {enabled: false}
components:
  storage:
    finance_db:
      backend: sqlite
  file_system:
    default:
      storage: finance_db
```

用 `reme start config=finance.yaml workspace_dir=.reme-shell-demo/finance-sqlite` 启动。该配置会切换整个宿主的默认文件系统，旧工作区不会自动迁移。

## 默认任务如何判断

每轮优先读取 `remefs://agents/plugin/auto-finance/TASK.md`。文件不存在时直接使用插件的[内置任务](src/reme_auto_finance/agent.yaml)，升级后重启即可使用新版。启动、查看和切换开关都不会创建任务文件。

用 `reme manage_agent action=get_task agent_name=auto-finance` 查看生效的任务。`source=default` 表示内置任务，`source=workspace` 表示使用工作区文件。自定义模板会替换整条用户消息。`{memory_dir}` 表示记忆目录，`{path}` 表示摘要路径，`{agent_name}` 表示插件实例名。系统提示词已要求调用 `read_inbox`。只改阈值时，保留占位符和其余业务规则。将完整正文保存到本机 `finance.md` 后执行

```bash
reme manage_agent action=update_task agent_name=auto-finance < finance.md
```

下个批次生效。确认不再需要自定义任务后，用 `reme manage_agent action=reset_task agent_name=auto-finance` 删除该文件，恢复跟随插件更新。

`reme-fs-mcp` 说明如何直接调用本批授权的文件工具。`reme-record` 指导模型维护有效结论、来源和未决影响，清理过时内容。用 `list_frontmatter` 查看文件名和文件头，查找已有笔记，用 `apply_patch` 修改摘要和主题正文，用 `update_frontmatter` 维护主题的描述和标签。读取本批输入后，Shell 可读写目标目录中的普通文件。

用 `manage_reminder` 查重和提交提醒。触发条件、P1 优先级和撤销限制由金融任务指定。每批可以只记录、只提醒、两者都做或保持静默。

以下是默认任务交给模型判断的提醒规则。每天最多一次由模型查重把关，存储层只处理相同内容的重复提交。

| 来源 | 触发条件 | 不触发的例子 |
| --- | --- | --- |
| 重大金融事件 | 正式决定或已确认的事实，广泛影响资金成本、交易规则或系统性风险 | 降息预期、常规财报、行情评论 |
| 重要 AI 事件 | 已发布的重大能力或成本突破，或已生效且影响整个行业的监管、算力限制 | 产品预告、榜单变化、常规升级 |
| BTCUSDT 日 K | 按北京时间计算，最新价相对当日开盘价的涨跌幅绝对值严格超过 5% | 恰好涨跌 5%、当天再次越线、新闻中的价格 |

[金融 Agent](src/reme_auto_finance/agent.py) 在准备每批材料时计算新闻发布至今的秒数 `age_seconds`。没有精确发布时间的公告、日程、已收盘行情和金银快照默认只作背景。默认任务要求仅对最近一小时内的重大新闻提醒，新闻的修改时间不重置时效。价格快讯和提及 BTC 的重大政策新闻由模型区分。

有符合条件的事件时，Agent 用 `manage_reminder(action="list", include_read_hours=24)` 对照自己的待处理提醒和最近 24 小时内已处理的提醒。同一新闻换来源不重发，BTC 按北京时间每天最多提醒一次。模型判断事件是否重复，系统拦截原文重试。提交成功表示进入收件箱，送达和已读另看回执。

## 工作区文件

| 路径 | 用途 |
| --- | --- |
| `remefs://plugin/auto-finance/SUMMARY.md` | 用 `reme list_context type=plugin agent_name=auto-finance` 读取的摘要，主题笔记在同一目录 |
| `remefs://agents/plugin/auto-finance/TASK.md` | 可选的自定义任务，由 `update_task` 保存，`reset_task` 删除 |
| `remefs://agents/plugin/auto-finance/agent.json` | 首次切换开关后保存 `enabled` |
| `remefs://agents/plugin/auto-finance/inbox.json` | 各来源游标、待确认消息及剩余队列、1,441 个分钟收盘价、日线摘要和金银请求计数 |
| `remefs://agents/remy/inbox.json` | 待处理的提醒 |
| `remefs://agents/remy/archive/*.jsonl` | 已处理或已撤销的提醒及后续回执 |
