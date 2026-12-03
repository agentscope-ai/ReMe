# 论文跟踪插件

[English](README.md)

这个插件用事件型 Proactive Runtime 持续跟踪论文。Connector 启动时采集一次，随后每小时读取 Hugging Face Daily Papers 最近最多 100 个条目，仅将新增或有变化的资料投给 `paper`。任务根据用户的关注方向筛选，必要时阅读 arXiv 原文，再由 `proactive-record` 整理本轮发现和提醒。一轮可以推荐多篇，也可以没有推荐。

## 启动服务

使用当前包含插件 YAML Skill 加载能力的 ReMe 0.4.3 源码或包含此能力的发布版。在运行 ReMe 的 Python 环境安装插件。此配置继承 proactive 的 Codex Wrapper，需要设置 `LLM_API_KEY`、`LLM_BASE_URL` 和可选的 `REME_MODEL_NAME`，并能通过 HTTPS 访问 Hugging Face 与 arXiv。

```bash
python -m pip install -e reme_studio/web/python -e ".[core]"
reme plugins install plugins/daily_paper
reme start config=daily-paper
```

默认工作区为启动目录下的 `.reme-paper`。专用配置启用论文采集，关闭继承的个人、桌面及财经采集。关闭浏览器后，后台服务仍按小时采集。在另一个终端中可以查看进度。

```bash
reme list_agent_inbox agent_name=paper
reme manage_proactive_runtime action=status agent_name=paper
reme list_task_reminders agent_name=paper
```

修改工作区的 `reme_agents/paper/TASK.md` 可以调整兴趣和提醒条件，下一轮会读取最新要求。输入保存在 `resource/hf_papers/`，重启后从已发布资料包恢复比对。相同内容以及仅投票数变化的条目不会再次投递。标题、摘要、作者、发表时间或项目链接有变化时再交给任务判断。近期数据流的覆盖有限，长期停机可能错过论文。

随包的 `paper-review` YAML Skill 说明怎样核对证据、比较以往推荐。私有工具 `read_paper` 接受 arXiv ID 和可选起始页，每次返回最多三页，每页最多 4,000 个字符，标明页码和截断情况。PDF 下载上限默认 20 MiB。只能读到摘要时，Skill 要求在结论中注明。值得保留的发现逐轮写入 `daily/YYYY-MM-DD/paper_*.md`，没有关键信息的事件可以直接完成。已有任务会话后可用 `reme ask_agent agent_name=paper 'query=刚才这篇论文为什么值得看？'` 追问。

## Live 展示

在仓库根目录完成上述安装后，运行 `reme start config=live`，在浏览器打开 `http://127.0.0.1:2333/`。ReMe 直接托管 `live/`，使用独立工作区 `.reme-live`。论文采集和阅读在浏览器关闭后继续执行。论文页按轮展示已提交的 Markdown，新闻和 BTC 标签页展示本地模拟场景。

页面通过 `POST /watch_proactive_overview` 订阅状态，通过 `POST /list_paper_records` 分页读取有运行回执的手记。后者默认每页 8 条，`before` 接受上一页返回的 `next_cursor`。回执随 Inbox 保留窗口滚动，原始手记继续保存在工作区的 `daily/`。公开部署时让同源入口仅转发首页、`/assets/` 和这两个只读 POST 接口。ReMe 服务的模型凭据和管理接口留在服务端。 设置 `REME_API_TOKEN` 时，由入口向这两个内部请求添加 `X-ReMe-API-Token`，浏览器只访问同源页面。

## 从 0.1 迁移

新工作流使用 `config=daily-paper`。原来的 `daily_paper`、`daily_paper_cron`、固定篇数的排行和 Cookbook 钉钉论文简报链路均已移除。旧工作区中的 Markdown 笔记可以继续阅读。
