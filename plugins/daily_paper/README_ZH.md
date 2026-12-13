# 每日论文插件

[English](README.md)

每日论文从 Hugging Face Papers 的周榜和月榜中筛选三篇论文，下载 arXiv PDF，生成中文论文解读和一篇约五分钟可读完的
中文简报。本目录是一个独立 Python distribution：单个 `reme.plugins` entry point 暴露 `plugin.yaml`，其中声明五个
Step backend，并在 `application_defaults` 下提供 Job 配置；通过 `plugins=["daily-paper"]` 显式启用这个已安装插件。

## 快速开始

### 1. 安装 ReMe 和每日论文插件

```bash
python -m pip install "reme-ai[core]>=0.4.2.3,<0.4.3"
reme plugins install plugins/daily_paper
```

### 2. 配置模型环境变量

按照 ReMe README 的[可选模型配置说明](../../README_ZH.md#可选模型配置)配置 LLM 环境变量，也可以使用其他兼容的模型和
服务商。工作流还需要能够访问 Hugging Face Papers 和 arXiv。

### 3. 带插件启动 ReMe

```bash
reme start plugins='["daily-paper"]'
```

未显式传入 `config` 时，ReMe 会加载 `default.yaml`，并将插件叠加到该服务上。插件随应用启动每天 08:00 运行的
`daily_paper_cron`；在另一个终端中，也可以通过 ReMe CLI client 手动生成简报：

```bash
reme daily_paper topics="Agent memory"
```

也可以直接调用 HTTP endpoint：

```bash
curl -s http://127.0.0.1:2333/daily_paper \
  -H 'Content-Type: application/json' \
  -d '{"topics":"Agent memory"}'
```

脚本需要无服务单次执行时，参见[一次性 Job](../../docs/zh/services.md#一次性-job)。常规使用采用上面的服务启动与客户端调用流程。

自定义应用配置需要提供 `agent_wrapper.default`、启用 tag index 的 `file_store.default`，以及
Daily Paper 和自动标签使用的 `search`、`read`、`list_tags`、`frontmatter_read` 和
`frontmatter_update` Jobs。

## 流程

```text
Hugging Face 周榜/月榜
          ↓
合并排名并排除昨日及近期已推荐论文
          ↓
RRF 排序后由 Agent 精选三篇
          ↓
下载并解析 arXiv PDF，生成三篇中文解读
          ↓
使用 search + read 关联历史记忆并生成简报
          ↓
生成记忆标签，由后台文件 watcher 刷新索引
```

`daily_paper_collect_step` 并发读取运行日期所在周和所在月的榜单，以及严格前一日的 Daily Papers。候选按 arXiv ID
合并，并排除昨日榜单和 `history_days` 窗口内已经推荐的论文。

`daily_paper_rank_step` 使用 reciprocal-rank fusion 合并周榜和月榜排名，最多保留 `candidate_limit` 篇；
`daily_paper_select_step` 再让无工具 Agent 精选三个唯一的候选 ID。非空 `topics` 只影响精选偏好，不改变固定数量。

`daily_paper_analyze_step` 下载 PDF 到 `resource/papers/`，复用已有的有效文件，并在页数、字符数和文件大小限制内提取
文本。三篇中文解读按精选顺序写入当天目录；扫描版或没有文本层的 PDF 会明确失败。

`daily_paper_digest_step` 以本次生成的三篇解读为事实来源，只开放只读的 `search` 和 `read` 来关联较早记忆。
代码会校验历史 wikilink、追加三篇源笔记链接，并重建当日索引。随后 `auto_tag_step` 会更新三篇解读及最终简报的
记忆标签 frontmatter，常规后台文件 watcher 会观察这些源文件变化并刷新派生索引。

## 参数

| 参数            |  默认值 | 作用                                                                                         |
|-----------------|--------:|----------------------------------------------------------------------------------------------|
| `date`          |    `""` | 运行日期；空值使用应用时区当天，非空值必须为 `YYYY-MM-DD`                                    |
| `force`         | `false` | 已有当日简报时仍重新生成                                                                     |
| `use_hf_mirror` | `false` | 使用 `HF_MIRROR_URL`；未配置时使用 `https://hf-mirror.com`                                   |
| `topics`        |    `""` | 精选论文时优先考虑的主题                                                                     |
| `weekly_weight` |   `0.7` | RRF 中周榜权重                                                                               |
| `history_days`  |    `30` | 历史推荐排重窗口                                                                             |

步骤级默认值包括：`candidate_limit=20`、`rrf_k=60`、`hf_timeout=600`、`hf_max_retries=3`、
`pdf_timeout=600`、`max_pdf_bytes=52428800`、`max_pdf_pages=35` 和 `max_pdf_chars=300000`。

数据客户端自动使用 `HTTP_PROXY`、`HTTPS_PROXY` 和 `NO_PROXY`。手动任务通过 `use_hf_mirror=true` 启用 Hugging Face
镜像；定时任务默认启用，可设置 `DAILY_PAPER_USE_HF_MIRROR=false` 改用官方服务。以下环境变量可覆盖数据源配置：

```dotenv
HF_MIRROR_URL=https://hf-mirror.com
ARXIV_MIRROR_URL=https://export.arxiv.org
```

## 产物

```text
.reme/
├── daily/
│   ├── YYYY-MM-DD.md
│   └── YYYY-MM-DD/
│       ├── <中文论文标题>.md       # 三篇，kind: daily-paper-analysis
│       └── <中文简报标题>.md       # 一篇，kind: daily-paper-brief
└── resource/papers/
    └── <arxiv-id>.pdf
```

Markdown 和 PDF 都通过同目录临时文件原子写入。`force=true` 会重新生成本次入选论文的解读和简报，并复用有效 PDF；
不会删除当天已有的其他笔记。网络错误、候选不足、无效 Agent 输出和无法解析的 PDF 都会明确失败。

## 验证

```bash
python -m pytest plugins/daily_paper -v
```

单元测试 mock Hugging Face、arXiv 和 AgentScope 边界，不访问外部服务。


## 部分结果与恢复

每篇论文独立处理，普通错误会被记录，后续论文仍会继续；任务取消会向上传播。结构化输出无效时，
最多额外请求一次更短的笔记，不重复下载和 PDF 提取。这只是提示词中的长度目标，不是服务端输出 token
限制；每次请求内部仍可能使用 SDK 的结构化输出策略回退。

成功一篇或两篇时，仅根据成功的笔记生成部分简报，并列出失败的 arXiv ID。此时 `success=true`，
`metadata.partial=true`；`analysis_count`、`failure_count`、`failed_papers`、`note_paths` 和 `pdf_paths`
提供结果明细。全部失败时 `success=false`，不调用简报模型。若简报本身生成失败，已完成笔记的路径仍保留在响应元数据中。失败回答还会列出已完成笔记路径、失败的 arXiv ID 和简短错误原因，默认 CLI 和 MCP 调用方无需显示元数据即可获得恢复信息。

已保存的部分简报沿用跳过策略；再次调用会返回 `partial=true` 和保存的失败 ID。使用
`reme daily_paper date=YYYY-MM-DD force=true` 重新生成，会重新运行正常选题流程，而非仅恢复失败论文。
调用方应检查 `partial`，不要把 `success=true` 理解为三篇论文全部成功。最终自动标签步骤仍可能报告自己的错误。
