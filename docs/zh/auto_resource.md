# Auto Resource `Beta`

Auto Resource 是 ReMe 的资源解读入口，目前处于 **Beta**。资源文件先进入 `resource/`（推荐按日期放置），再被解读成 daily
资源卡片；卡片文件名由 LLM 生成的 frontmatter `name` 决定，并通过 `source_resource`
追溯原始文件。

<p align="center">
  <img src="../figure/auto-memory-resource.svg" alt="ReMe Auto Memory 与 Auto Resource 写入 daily 记忆卡片的流程" width="92%">
</p>

关于 workspace 分层、`resource/` 和 `daily/` 的通用文件语义，见 [Memory as File](./memory_as_file.md)。对话进入 daily 的流程见
[Auto Memory](./auto_memory.md)。

```text
resource/[YYYY-MM-DD/]<resource_file>
  ├─ step 1: daily/YYYY-MM-DD/<generated_name>.md # 资源解读卡片
  ├─ step 2: source_resource 指回原始资源
  └─ step 3: daily/YYYY-MM-DD.md                  # 当天索引再串起来
```

## 它记录什么

它不只是搬运文件内容，而是把资料里以后方便检索和理解的信息提炼出来：

- 核心内容：这份资料主要讲什么。
- 结构脉络：章节、表格、字段、数据组织方式。
- 关键细节：重要数字、名称、日期、结论。
- 背景用途：这份资料为什么存在，和当前工作有什么关系。
- 可行动项：任务、截止时间、后续跟进。

简单说，它负责把“文件存档”变成“资料可用”。

## 原始资料入口

Auto Resource 以 `resource/` 作为原始资料入口。推荐按日期放置，目录日期会决定它进入哪一天的 daily 记忆层；也支持直接放在
`resource/` 根目录，首次处理时使用应用时区中的今天。之后即使跨天更新或删除，也会通过精确匹配
`source_resource` 继续操作原 daily 卡片，不会重复新建卡片或留下孤立链接。

示例目录：

```text
workspace/
  resource/
    quick-note.txt             # 进入今天的 daily
    2026-06-20/
      market-report.md
      meeting-notes.csv
```

当前 Beta 版本以文本类资源为主，例如 `md`、`txt`、`json`、`jsonl`、`csv`、`yaml`、`html`；图像资源（`png`、`jpg`、`jpeg`、`webp`、`gif`、`bmp`、`tiff`、`heic`）会生成 caption 卡片，见下文[图像资源](#图像资源)一节。

内部由统一的 `AutoResourceStep` 接收每批变更，并将每一项交给配置中第一个匹配它的 processor。
`AutoImageResourceStep` 声明图像后缀匹配规则，`AutoTextResourceStep` 作为最后的 fallback。后续新增模态时，
只需注册新的 processor、提供独立 prompt 并在 `dispatch_steps` 中增加一项，无需修改 router。

## 资源保留与 TTL

`default` 配置保留原始资料。`proactive` 内置 `resource_cleanup_cron`，每小时整点检查一次，启动时不立即清理。
默认保留 3 天，截图目录保留 1 天。直接修改 `proactive.yaml` 中的任务即可：

```yaml
jobs:
  resource_cleanup_cron:
    backend: cron
    cron: '0 * * * *'
    ttl_days: 3
    overrides:
      screenshot: 1
    steps:
      - backend: cleanup_resource_step
```

清理自动读取 `resource_dir`，递归发现 `YYYY-MM-DD` 日期目录，新采集源自动继承默认 TTL。
`overrides` 的键是相对 `resource_dir` 的目录路径，作用于整个子树；更具体的目录规则优先，不支持通配符或包内覆盖。
天数必须是正整数。按应用时区计算 `今天 - 目录日期 >= TTL`，不是按修改时间或精确的 24/72 小时计算。

清理保留非日期目录中的散文件和采集进度；正在写入、待投递、待处理或处理中的事件引用的资源会延后删除，
消费完成后在后续检查中清理。禁用或尚未加载的 Runtime 的未读事件同样受保护。资源引用损坏或缺少必要字段时，在删除任何资料之前停止本轮清理。
清理只作用于工作区内的资源目录，不跟随目录符号链接。永久资料应放在 `resource_dir` 外。
清理与采集、上传和事件入队在同一进程内通过锁协调；不支持多个 ReMe 进程共享工作区时的并发清理。
平台不支持安全的目录删除时，本轮清理会失败并保留资料。
设置 `jobs.resource_cleanup_cron.enabled=false` 可关闭任务。

资源清理独立于 file catalog：旧 catalog TTL 参数、过期过滤和清理 Step 已移除，无需配置额外组件。
文件删除后的派生记录由现有文件变更处理路径更新。财经新闻的短期去重记录保存在源目录的 `progress.json`，不随日期资源删除。

## 定时屏幕采集

`config=proactive` 默认启用 `screen_capture_cron`，按应用时区每 5 分钟采集截图，启动时不立即采集。
截图独立投递给 `auto_memory` Runtime，与 Codex 对话采集互不依赖。可用 `jobs.screen_capture_cron.enabled=false` 关闭，
或在 `screen_capture_step` 中设置 `runtime_names`，指定接收截图的事件触发 Runtime。

截图步骤为每个显示器保存一张原尺寸 PNG，并在发布 `metadata.json` 前保存接收方名单。
观察事件列出全部 PNG 的工作区相对路径，投递中断后沿用已保存的目标和事件 ID。

```text
resource/screenshot/YYYY-MM-DD/hhmmss_<uuid4前六位>/
  1.png
  2.png
  metadata.json
```

目录按采集器 `source`、应用时区日期、时分秒和 UUID4 前六位组织。截图的 `source` 为 `screenshot`。
`metadata.json` 是本次采集的资源清单，通过包内相对路径关联原始文件。事件 ID 由包的工作区相对路径生成。
目录规则变化不会迁移已有资源包；资源的可用期限遵循上述 TTL 与待处理引用保护。

manifest 使用 `ResourceMetadata`：带时区的创建/更新时间、source、description、采集 Step 类名和包内文件列表。
任一屏幕失败都会清理未完成的资源包，不投递事件；取消时等待同步采集退出并清理。macOS 需要实际宿主进程的屏幕录制权限，
无图形会话或显示器不可用时该轮失败。采集不调用 LLM，由事件触发的 Proactive Agent 独立解读。

截图逐屏与最近保存的一组比较，以 RGB 完全相同的像素占比作为相似度。显示器布局和图像尺寸不变，且每屏相似度都超过 99% 时，
不生成截图资源包或事件；否则保留全部屏幕供理解上下文。恰好 99% 仍保存，比较基准不会随跳过的截图更新。
截图 Step 通过 `similarity_threshold` 配置阈值，默认为 `0.99`；
设为 `1` 时仅跳过完全相同的图像。局部变化不足 1% 时可能被过滤，包括小范围的文字变化。
截图过滤不影响新增 Codex 对话的投递。

## 定时 Codex 对话采集

`codex_dialogue_cron` 每五分钟读取 `${CODEX_HOME:-~/.codex}/sessions` 中的新增记录。首次启动建立基线，
重启从已有游标继续。采集覆盖用户输入、助手的可见进度和最终回答、工具调用和结果。推理、ReMe 自身及子 Agent 会话不进入资源包。

每个 Job 使用两个 Step。下表的目录均相对于配置的 `resource_dir`，同一批次共用 `YYYY-MM-DD/HHMMSS_<suffix>`。

| Step | 文件与用途 | 默认上传和投递 |
| --- | --- | --- |
| `codex_trace_step` | `codex_trace/<批次>/dialogue.jsonl` 和内嵌图片。工具行用 `role=tool_call/tool_result` 和 `call_id` 关联，保留工具名、参数、结果及来源提供的状态。 | 显式 `remote_client: null`，`runtime_names: []`，只保存本地文件。 |
| `harness_dialogue_step` | 从本批 JSONL 生成 `codex_dialogue/<批次>/dialogue-<cwd-hash>.md`，按工作目录拆分为独立 Markdown 和 Event，保留会话、轮次和消息顺序，仅附正文引用的图片。只有工具活动时跳过。 | 继承 Job 的 `remote_client`，默认接收方为 `[auto_memory, auto_project_reme, auto_dream_personal, auto_dream_wiki]`。 |

每一行 JSONL 都带有稳定的 `harness` 标识（`codex` 或 `claude_code`）、带时区的消息时间、原会话工作目录 `cwd`、
会话 ID、线程 ID 及来源可提供的轮次 ID。Markdown 的 YAML 文件头和新事件也带有相同的 Harness 标识。
两个 `metadata.json` 的主文件条目（`files[0]`）都声明 `harness`、`working_directories`、`first_event_at`、
`last_event_at`，范围按各自实际收录的消息计算。清单的 `created_at` 表示采集时间。上传后工作目录仍指向原会话。

上传地址和接收方可在每个 Step 独立配置。将第一步的 `remote_client` 设为已配置的 HTTP 客户端名称，例如桌面使用的
`remote`，即可单独上传执行记录。接收方为空时只归档，设为 `[auto_dream_procedural]` 时还会通知流程记忆 Runtime。
客户端为空时，通知交给同一进程的 Runtime。`proactive` 预设提供这些 Runtime，独立的 `collector` 预设不启动 Runtime。在后者上使用 HTTP 客户端通知远端，或将接收方留空以便在本机归档。两个包各带清单和所需图片，可以发给不同实例。Studio 的连接器开关控制整个 Job，接收方设置作用于 Markdown。连接器状态汇总两个包的待投递数量和错误，也包含没有接收方但尚未完成的上传。

写盘前会遮盖文本中的常见凭证，包括敏感字段、带凭证的 URL 和 Bearer token。长工具参数和输出保留首尾并标记截断。
图片保留原始字节，未嵌入日志的图片只记录缺失数量。工具调用与结果可能位于不同批次，可用会话 ID 和调用 ID 配对。

采集会按待投递执行记录或可读对话的完整事件大小分批，将问答标识和图片路径都计入默认的 32 KiB 收件箱条目上限，跨包保留全部图片和轮次标识。
单条原生日志无法容纳时报告错误并保留读取位置。远端路径转换后会再次检查完整事件大小；超限时保留待投递状态，不把拒收当作已完成。

`codex_dialogue/progress.jsonl` 保留原读取位置和去重记录，`pending.json` 记录未完成批次。发布或投递中断后沿用该包的路径和接收方。
JSONL 在本地发布后，一个目的地投递失败时，同批的另一份包仍可投递。下次运行只重试未完成的投递，完成后推进读取位置。
升级前已生成的合并包仍可读取，未完成的旧批次按原配置完成，后续批次采用双包布局。

## 定时 Claude Code 对话采集

`claude_code_dialogue_cron` 每五分钟扫描 `${CLAUDE_CONFIG_DIR:-~/.claude}/projects/*/*.jsonl`。
第一步为 `claude_code_trace_step`，写入 `claude_code_trace/<批次>/dialogue.jsonl`；第二步共用
`harness_dialogue_step`，写入 `claude_code_dialogue/<批次>/dialogue-<cwd-hash>.md`。上传、投递、图片和恢复机制与 Codex 相同。
Claude Code 的 `tool_use` 和 `tool_result` 归入执行记录。用户 UUID 标识轮次，助手的 `end_turn` 标识最终回答，
未完成的文本块跨扫描保留。采集排除合成输入、思考、压缩摘要、团队及子 Agent 记录。

## 定时财经采集

`config=proactive` 每五分钟独立运行各采集任务。

| 任务 | 数据源和文件 |
| --- | --- |
| `finance_news_cron` | [财联社电报](https://www.cls.cn/telegraph)写入 `news.md`，`news.jsonl` 用于去重 |
| `gold_quotes_cron` | 腾讯现货黄金（XAU/USD），写入 `gold.md` 和 `gold.jsonl`，单位为美元/金衡盎司 |
| `oil_quotes_cron` | 腾讯 WTI 原油期货（CL），写入 `oil.md` 和 `oil.jsonl`，单位为美元/桶 |
| `nasdaq_quotes_cron` | 腾讯纳斯达克综合指数（IXIC），写入 `nasdaq.md` 和 `nasdaq.jsonl`，单位为指数点 |
| `btc_quotes_cron` | [Binance BTC/USDT 现货行情](https://developers.binance.com/en/docs/products/spot/faqs/market_data_only)，写入 `btc.md` 和 `btc.jsonl` |

黄金、原油和纳指按相对昨收的涨跌幅判断，BTC 使用滚动 24 小时涨跌幅。默认 `auto_fin` 任务在绝对涨跌幅达到 3% 时
提醒，相关财联社电报用于补充背景。

新增电报或行情有变化时，在 `resource/<source>/YYYY-MM-DD/hhmmss_<suffix>/` 发布资源包。行情事件引用 Markdown，JSONL 保留用于历史恢复和去重。
Markdown 明确列出价格、单位、比较基准和采集时间；腾讯行情标注报价时间，BTC 标注滚动统计的起止时间。
电报回看最多 24 小时，按新闻 ID 去重。已发布但投递未完成的事件会重试。

在一个终端运行 `reme start config=proactive`，在另一个终端运行 `reme manage_proactive_runtime action=status agent_name=auto_fin`
查看任务的 `TASK.md`。启动时用 `jobs.<任务名>.enabled=false` 关闭对应采集任务。

## 图像资源

文本和图像共用 agent-wrapper 与笔记写入工具；图片输入只是在理解提示词旁加入原生 AgentScope 图像块。
Agent 写入一张 caption 卡片并链接原图。卡片正文以 `![[resource/...]]` 嵌入链接开头，frontmatter 携带
`kind: image` 与 `media_type`，文本检索因此可以通过 caption 命中图像内容。

图像处理默认开启（`include_images=true`），需要绑定兼容模型与 formatter 的 AgentScope wrapper。
通过 `components.agent_wrapper.<name>.as_llm` 配置模型，在资源 Step 上用 `agent_wrapper` 选择对应 wrapper。
原图片 Step 的 `as_llm` 覆盖项和自动选择 `as_llm.vision` 的逻辑由此绑定方式替代。
图片由 Agent 使用配置的模型与工具完成解读，工作流可能包含多轮模型请求。

每次解读图片都会新建会话，处理记录可通过返回的 `agent_session_id` 查找。更新同一张图片时，仍然修改原来的卡片。
卡片正文应包含原图引用和 `## Caption` 下的描述或文字转录，不能留空或直接写入 JSON。
`status` 留给后续流程填写，更新卡片时保留原值。

自定义图片提示词使用 `prompt_dict.resource_instructions`，中文使用 `resource_instructions_zh`。公共创建或更新模板通过
`{resource_instructions}` 插入图片要求；没有该占位符时，图片要求追加到末尾。

在 `auto_resource` 调用或 Job 默认值中设置 `include_images=false`，会跳过图片的**全部事件，包括删除**。
调用参数优先于 Job 默认值，两者都未设置时默认开启。监听任务可设置 `jobs.resource_watch_loop.include_images=false`，
手动任务默认值可设置 `jobs.auto_resource.include_images=false`。图片子类通过现有逐资源结果和 warning 日志说明跳过原因，
不影响文本处理。已有图片卡片保持不变，即使原图被删除也不清理。重新开启不会自动补处理旧事件，需要显式把相关路径再次提交给
`auto_resource`。尊重 wrapper 配置的图片数量上限，每次资源调用至少需要容纳一张图片，不会自动提高上限。

在启动常驻服务时配置 wrapper，例如将每个 Agent 上下文的图片上限设为一张：

```bash
reme start components.agent_wrapper.default.context_config.max_image_num=1
```

监听任务会自动处理资源变更。如需显式重新处理已存在的 `resource/photo.png`，在另一个终端使用同一 workspace 调用客户端：

```bash
reme auto_resource include_images=true changes='[{"path":"resource/photo.png","change":"modified"}]'
```

宽或高超过 2048px 的图像会降采样，格式不被模型接受的图像会转码；这些处理只发生在请求前的内存副本中，
`resource/` 下的原图文件不会被修改。图像处理开启时，图像变更会原地更新卡片，图像删除会清理关联卡片。

在完整解码前，系统会检查图像尺寸，默认上限为 40,000,000 像素；超限图像或 Pillow
decompression-bomb 警告只会导致当前资源失败。缩放或转码前，会按 EXIF orientation 校正仅用于请求的内存副本。
尺寸过大的 JPEG 会先使用 decoder-level downsampling，并在需要时再完成最终缩放。
VLM 请求的 MIME 和卡片 frontmatter 中的 `media_type` 都使用 Pillow 根据实际图像字节识别的格式，
而不是直接信任文件扩展名。

图像预处理使用 `core` extra 中的 Pillow。HEIC 资源还需要可选的 `image-heif` extra：
`pip install "reme-ai[image-heif]"`。其他受支持图像格式不会加载或依赖 HEIF 插件。

## 资源卡片

每个资源文件会生成一张 daily 资源卡片。创建时先使用资源文件 stem 作为临时路径，对应 processor 写入后，系统会根据 frontmatter `name`
重命名文件：

```text
resource/2026-06-20/market-report.md
        ↓
daily/2026-06-20/市场报告要点.md
```

资源卡片通过 frontmatter 关联原始文件：

```yaml
source_resource: "[[resource/2026-06-20/market-report.md]]"
```

对于已启用处理的资源，文件更新时 Auto Resource 只会通过精确匹配的 `source_resource` 找到对应卡片并更新；文件删除时也只会清理显式关联的
daily note。缺少该来源标记的同 stem 笔记会被视为用户笔记并保留，新资源卡片则会使用无冲突路径。

处理失败时，`modified` 会标明卡片文件有没有变化。Agent 写完文件后再报错或被取消，已写内容仍然保留；
系统会尝试补齐通过 `source_resource` 关联的卡片元数据，并更新当天索引，调用仍按原来的错误或取消结束。
图片笔记未通过格式检查时也会报错，已写内容同样保留。失败的调用不会自动重试。

## 当天索引

资源卡片会进入和 Auto Memory 相同的 daily 记忆层。当天的 `YYYY-MM-DD.md` 会作为索引页，把这些资源卡片组织起来：

```text
daily/
  2026-06-20.md
  2026-06-20/
    市场报告要点.md
    会议纪要整理.md
```

以后想回看这一天处理过哪些资料，先看 `YYYY-MM-DD.md`；想看某份资料沉淀了什么，再进入对应的资源卡片。

## 同时保留原始资料

解读后的 daily note 负责“好读”，原始资源负责“可信”。

Auto Resource 解读资料时不会挪动原始文件。启用[资源 TTL](#资源保留与-ttl) 后，过期来源文件会按保留策略删除；
需要长期保留的原件应放在 `resource_dir` 之外。

## 后续流向

Auto Resource 生成 daily 层的资源解读；[Auto Dream](./auto_dream.md) 从直接收到的新增事件资料维护 `digest/`，不扫描这些 daily 记录。Codex/CC 的 MD 默认同时投递给两者。默认实时检索会
索引 daily 卡片和 digest 节点。手动 `reindex` 只基于摄取流程已经接受的 chunks 重建检索索引，不会把原始资源文件加入检索范围。
详见 [Memory Search](./memory_search.md)。
