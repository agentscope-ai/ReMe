# Finance Watch

Finance Watch 是 ReMe 的可选插件，默认关闭。它从财联社读取快讯，从币安读取 BTCUSDT 日 K，整理金融笔记，并将符合条件的提醒写入 `remy` 的个人收件箱。

## 安装和启用

先安装当前工作区的 ReMe 和匹配的引擎。插件依赖 `finance-mcp>=0.2.1,<0.3`。如果本地有同级的 `finance-mcp` 仓库，在 ReMe 根目录运行以下命令。使用已发布的兼容版本时可省略 `-e ../finance-mcp`。

```bash
python -m pip install -e ../finance-mcp -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
```

把 `finance-watch` 加到宿主配置的 `plugins` 列表中，重启 ReMe 即可启用。插件沿用宿主的文件系统和模型。每 5 分钟，金融 Agent 一次读取最多 20 条未消费快讯和 1 条 BTCUSDT 当日日 K，根据当前任务决定是否记笔记、是否提醒。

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

## 一轮如何运行

[私有定时任务](src/reme_finance_watch/plugin.yaml) `run_finance_watch` 每 5 分钟按顺序采集、领取和处理一批数据。消息到达不会额外唤醒模型。两个来源都没有可用数据时跳过本轮。

- **快讯**首次取最近 5 分钟，此后沿游标按时间顺序读取，向前重查 2 分钟。相同 ID、相同修改时间只消费一次，修订再次交给 Agent。超过 20 条的部分从下一条未消费快讯继续。停机后从原位置分段追赶，单次向前扫描最多 1 小时，不按新闻年龄跳过积压。
- **BTC** 每轮都向币安取一次北京时间当日日 K。涨跌幅 `change_pct` 等于 `(最新价 - 日开盘价) × 100 / 日开盘价`，单位为百分数。当天已经提醒或价格没变，仍提供本轮快照。两个采样点之间的短暂越线可能看不到。
- **失败时** 一个来源不可用就只提供另一个。快讯先与游标一起保存，Agent 读取本批并完成后才确认。执行失败或中断时，下一轮重试原快讯，并重新取日 K。同一轮重复读取不会换数据。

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

[采集代码](src/reme_finance_watch/connector.py) 只提供数据和发布时间距今的秒数 `age_seconds`。默认任务要求仅对最近一小时内的重大新闻提醒，新闻的修改时间不重置时效。价格快讯和提及 BTC 的重大政策新闻由模型区分。

Agent 按 `reminder_skill` 先查历史，再通过 `manage_reminder` 直接提交。收件箱按来源和 `dedup_key` 去重。相同事件需要沿用同一键，提示词的业务判断可能出错。提交成功表示进入收件箱，送达和已读另看回执。

## 工作区文件

| 路径 | 用途 |
| --- | --- |
| `remefs://dream_global/finance/OVERVIEW.md` | 金融笔记和摘要 |
| `remefs://agents/finance_watch/TASK.md` | 可选的自定义任务，由 `update_task` 保存，`reset_task` 删除 |
| `remefs://agents/finance_watch/control.json` | 首次切换开关后保存启停状态 |
| `remefs://agents/finance_watch/inbox.json` | 财联社游标和待确认的快讯页 |
| `remefs://agents/remy/inbox/n_<hash>.json` | 每条提醒的内容和处理状态 |
