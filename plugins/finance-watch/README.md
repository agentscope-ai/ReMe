# Finance Watch

Finance Watch 是 ReMe 的可选插件，默认关闭。它从财联社读取快讯，从币安读取 BTCUSDT 日 K，整理金融笔记，并将符合条件的提醒写入 `remy` 的个人收件箱。

## 安装和启用

先安装当前工作区的 ReMe 和匹配的引擎。插件依赖 `finance-mcp>=0.2.1,<0.3`。如果本地有同级的 `finance-mcp` 仓库，在 ReMe 根目录运行以下命令。使用已发布的兼容版本时可省略 `-e ../finance-mcp`。

```bash
python -m pip install -e ../finance-mcp -e ./plugins/finance-watch
reme plugins validate ./plugins/finance-watch
```

把 `finance-watch` 加到宿主配置的 `plugins` 列表中，重启 ReMe 即可启用。插件沿用宿主的文件系统、模型和 `record-skill`，会将快讯和触发提醒的行情交给模型整理。

如需用 `manage_agent` 暂停或恢复采集和整理，在授权名单中加入 `finance_watch`。下面以默认配置为例。列表会整体替换，请保留已有的插件和 Agent。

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

## 提醒规则

| 来源 | 触发条件 | 不触发的例子 |
| --- | --- | --- |
| 重大金融事件 | 正式决定或已确认的事实，广泛影响资金成本、交易规则或系统性风险 | 降息预期、常规财报、行情评论 |
| 重要 AI 事件 | 已发布的重大能力或成本突破，或已生效且影响整个行业的监管、算力限制 | 产品预告、榜单变化、常规升级 |
| BTCUSDT 日 K | 按北京时间计算，最新价相对当日开盘价的涨跌幅绝对值严格超过 5% | 恰好涨跌 5%、当天再次越线、新闻中的价格 |

[采集器](src/reme_finance_watch/connector.py) 每 5 分钟检查财联社，每批最多 20 条，向前重查 2 分钟，停机后最多回看 1 小时。模型只提议新闻提醒，[插件代码](src/reme_finance_watch/agent.py) 会核对本批来源、发布时间和影响范围。相同事件沿用同一去重键，写入失败会重试，超过 1 小时的新闻不再补发。

BTC 由程序独立判断。每分钟采样一次，当天首次触发后停止取价，北京时间次日零点重新计算。开盘价为 100 时，105 不触发，105.01 触发。两次采样之间短暂越线又回落可能漏报。

## 工作区文件

| 路径 | 用途 |
| --- | --- |
| `remefs://dream_global/finance/OVERVIEW.md` | 金融笔记和摘要 |
| `remefs://agents/finance_watch/TASK.md` | 首次启动时从[任务模板](src/reme_finance_watch/agent.yaml)创建，以后保留用户修改 |
| `remefs://agents/finance_watch/control.json` | 首次切换开关后保存启停状态 |
| `remefs://agents/finance_watch/inbox.json` | 采集进度、待处理批次、近期事件键和待重试的提醒 |
| `remefs://agents/remy/inbox/n_<hash>.json` | 每条提醒的内容和处理状态 |

删除笔记不会重置去重记录。提醒写入收件箱时状态为 `pending`，实际送达和用户已读由渠道回执确认。三个定时任务及工具授权见[插件配置](src/reme_finance_watch/plugin.yaml)。
