# PRM 重构方案 — proactive_runtime 多维度 reward（Part A 骨架 × Part B rubrics）

状态：重构方案 v1（供讨论，尚未实现）。更新日期：2026-12-09。

本文件是重构讨论与实现的持续维护入口：修改直接更新对应章节，关键决定记录在末尾。
契约骨架完全采用 Part A（《Proactive runtime 多维度 reward 评测方案》2026-12-07 版），
五个维度的具体 metric 与 rubric **严格按 Part B 的 12 条**，不沿用 Part A 正文中的初版
rubric 列表，也不沿用旧 prm 的 rule/judge 混合连续分。两份意见冲突时以 Part B 为准，
冲突裁决见 §0.2。

Part A 原始草案（jinli.yl 提交，2026-12-07 版）保留于同目录 `part_a_spec.md`，供对照；
本文件是其上的实现/重构方案，代码注释中的「PLAN §X」均指本文件。

## 0. 原则与冲突裁决

### 0.1 不变式（来自 Part A）

- 评测对象：一个 proactive runtime 的**一次执行**，范围由 `context.json` 声明。
- 四参数入口 `evaluate(harbor_data_path, rollout_path, task_content, harness)`，不扩参。
- rubric 原始结论二元：整数 1 / 0 / null；权重、归一化、总分全部由程序计算。
- **尽可能一切判定皆为 0/1 价值判断，避免打分**（2026-12-09 补充）：judge 与 rule
  都不输出连续分、档位分或百分比；judge 只回答「满足/不满足/无法判断」，必要时输出
  分类标签由程序查二元表。连续量只允许出现在程序聚合层（加权平均、coverage、bonus）。
- 输出统一 `RuntimeReward`：`gate_passed` + `reward` + 五维 `metrics` + `metadata`；
  每个 `MetricResult` 带 `status/score/applicable_count/scored_count/passed_count/coverage/rubrics`。
- M1 为 gate；M2–M5 维度权重沿用旧 `benchmark/prm/config.yaml`：
  retrieval 0.15 / timing 0.20 / reminder 0.35 / memory 0.30。
- judge 内部固定，走 AgentScope `OpenAIChatModel.generate_structured_output` + 公共
  Pydantic `JudgeResult`；凭据从环境变量读取。
- 输入错误（身份/范围/关联无法确认、路径不存在、任务文本为空）直接抛错；
  证据缺口逐条标 `insufficient_evidence`，不整轮丢弃。

### 0.2 Part A ↔ Part B 冲突裁决

| 冲突点 | 裁决 |
|---|---|
| Part A 每维 4–7 条 rubric vs Part B 共 12 条 | 按 Part B：M1×1、M2×2、M3×2、M4×4、M5×3（§4） |
| Part A M1 含 execution_completed / decision_valid / record_location_valid | 移出 gate。决策存在性归 M3 的 `outbox_decision_present`；执行结果仍记录在 context.outcome 与 metadata，但不再是独立 rubric |
| Part A retrieval 含 recall/NDCG 风格 gold 依赖 | 删除。M2 全部 LLM-as-judge（Part B「均 llm as judge」），无 gold recall/NDCG |
| Part B M3「credit 矩阵」vs「0/1 价值判断、避免打分」 | 矩阵**退化为二元判定表**：judge 输出偏差类别，程序查表直接得 0/1，全程不计算连续 credit；旧矩阵的相对严重度只作为「哪些类别算过」的设计依据（§4.3） |
| Part B M5「link 加分」vs Part A 纯加权平均 | link 为**加分项**：M5 基础分 = compact/supported 加权平均；link 得 1 时加固定 bonus（默认 +0.1，封顶 1.0），得 0 或 null 不扣分；link 不计入 coverage 分母（§5.2） |
| Part A `no_repeated_content` 对照全部 before 历史 | 按 Part B：M4 repeat 只对照**最近若干次**提醒，且优先使用 M2 judge 顺带提取的 recent reminders（§4.4） |
| Part A 布局只打包 daily/ | M3 需要 outbox 证据：before/after 增加归档 `<agent_dir>/outbox/notifications/`（§2.2） |

## 1. 目标目录与旧 prm 迁移映射

新代码独立成包 `benchmark/proactive_runtime/`；旧 `benchmark/prm/` 及其 6 份单测已于
2026-12-10 **删除**（真实 judge + 原生 rollout 冒烟通过后执行）。

```text
benchmark/proactive_runtime/
├── PLAN.md            # 本文件
├── __init__.py
├── evaluate.py        # 四参数入口 + gate/总分聚合 + 批量 CLI（薄外层）
├── schema.py          # 契约模型 + 聚合纯函数（aggregate_metric / aggregate_reward / DECISION_TABLE）
├── evidence.py        # Harbor 归档加载、身份/范围校验、历史扫描、记录解析、路径映射
├── trajectory.py      # parse_codex() / parse_claudecode() + 统一工具证据整理 + 解析 logger
├── judge.py           # 内部固定 AgentScope OpenAI judge + 公共校验
├── export_harbor_full.py  # 外层：试点档案 → 官方 Harbor 任务包 + trial/job（§2.5）
├── harbor_templates/      # 任务包模板：Dockerfile / test.sh / run_verifier.py
├── prompts/
│   └── common.md      # 公共评测原则（防注入、只依据证据、逐条给理由和引用）
└── metrics/
    ├── base.py        # 共享助手（judged→RubricResult、证据裁剪），无评分逻辑
    ├── fundamental.py # M1：rule
    ├── retrieval.py   # M2：judge ×2 + recent_reminders 提取
    ├── timing.py      # M3：outbox rule + judge 分类 + 二元判定表
    ├── reminder.py    # M4：judge ×4
    └── memory.py      # M5：judge ×2 + link rule（bonus）
```

每个 metrics 模块自带：专属 system prompt 片段、rubric 定义（ID/适用条件/通过/失败/
所需证据/weight）、证据裁剪逻辑。不做注册插件或多级配置覆盖。

### 旧代码迁移映射

| 旧 prm 资产 | 去向 |
|---|---|
| `textutil.py`（similarity/markdown_links/normalize） | 迁入新包共享工具：相似度只做 repeat 候选预筛，markdown_links 供 M5 link rule |
| `trajectory.py` 的 split_record / HistoryRecord / record_timestamp / list_history_records | 迁入 `evidence.py`（frontmatter 与 daily 历史解析契约不变） |
| `trajectory.py` 的 agentscope session 解析、classify_tool | **重写**为 codex/claudecode 原生解析（§7）；工具分类思想保留 |
| `metrics/m3.py` 的非对称 reminder 得分矩阵 | 迁入 `metrics/timing.py` 作 credit 矩阵（§4.3），输出改为分类→credit→二值 |
| `config.yaml` 的维度权重 0.15/0.20/0.35/0.30 | 成为 `schema.py` 默认常量；不再提供 config 文件层 |
| `judge.py`（urllib OpenAI 兼容 + extra_body） | **废弃**，重写为 AgentScope structured output |
| `rubrics.py`（extend/replace 注册表） | **废弃**：rubric 是各 metric 模块内的数据，不走配置覆盖 |
| `metrics/m2.py` recall/NDCG/query_terms/budget、gold history_evidence | **废弃**（Part B 全 judge）；gold 统计指标留待有标注数据集时独立扩展 |
| `run.py` 的 gate×加权聚合、fail-fast 多轮逻辑 | 聚合关系迁入 `evaluate.py`；**单次执行独立评分**，不再 fail-fast 连带后续轮 |
| `backfill_traces.py` / `check_seed.py` / `config_artifact_only.yaml` / examples | 不迁移（pr-bench 专用）；新套件用 Codex/Claude Code 真实样例另做最小 fixture |
| `tests/unit/test_prm_*.py` | 保留至切换；新测试独立成 `tests/unit/test_proactive_reward_*.py` |

## 2. 输入契约

### 2.1 evaluate 签名（与 Part A 完全一致）

```python
async def evaluate(
    *,
    harbor_data_path: str | Path,
    rollout_path: str | Path,
    task_content: str,
    harness: Literal["codex", "claudecode"],
) -> RuntimeReward: ...
```

只读输入、只返回结果；JSON 落盘、批量与数据集统计由外层 CLI 处理。
`evaluate` 负责关闭本次创建的 judge 客户端；调用方取消时传播取消。

### 2.2 Harbor 归档布局（Part A 布局 + outbox 扩展）

```text
trial/artifacts/proactive_runtime/
├── context.json
├── before/
│   ├── daily/<date>/*.md
│   └── <agent_dir>/outbox/notifications/*.json    # 新增：轮前投递基线
├── after/
│   ├── daily/<date>/*.md
│   └── <agent_dir>/outbox/notifications/*.json    # 新增：轮后投递状态
├── sources/                                       # 事件原文与按需引用文件，保留 workspace 相对路径
└── reminder_deliveries.json                       # 按需，第一版不评真实用户侧重复打扰
```

outbox 路径依据现行实现：`NotificationOutbox.directory_for(agent_directory)` =
`<agent_dir>/outbox/notifications/`，文件为 `NotificationDelivery`
（`reme/schema/agent_outbox.py`，含 status: prepared/delivered、notification 引用与
created_at）。before/after 各存一份，用于区分「本次新增投递」与历史投递。
before 在 agent 启动前冻结、after 在执行完成且验证器改写环境前冻结（Part A 边界不变）。

### 2.3 context.json v1（提案，待真实 Harbor 导出确认）

```json
{
  "schema_version": "proactive-runtime-context-v1",
  "runtime_name": "finance_stock",
  "run_id": "finance_stock_001",
  "harness": "codex",
  "session_id": "<原生会话 ID，用于与 rollout 核对>",
  "turn_range": {"start": "<turn id 或行号>", "end": "<turn id 或行号>"},
  "started_at": "2026-12-07T10:00:00+08:00",
  "ended_at": "2026-12-07T10:03:00+08:00",
  "workspace_root": "<原始 workspace 绝对路径，仅用于路径映射>",
  "record_paths": ["daily/2026-12-07/finance_stock_100000.md"],
  "event_paths": ["resource/stock_quotes/2026-12-07/100000_x/quotes.jsonl"],
  "skill_paths": [],
  "sources": {"resource/...": "sources/resource/..."},
  "history": {"scope": "daily/", "complete": true, "excluded": [], "failed": []},
  "outbox": {"scope": "<agent_dir>/outbox/", "format": "notification-delivery | legacy-daily-sidecar", "complete": true},
  "outcome": {"status": "completed | skipped | failed | interrupted", "evidence_ref": "rollout:line:25"},
  "annotations": {"reminder_action": "P1", "record_action": "write"},
  "provenance": {"source": "<原始数据来源说明>", "rollout_conversion": null}
}
```

- `annotations` 可选（2026-12-09 确认可行）：M3 二元判定表的 gold 标注；缺失时 M3
  judge 直接按 TASK.md+事件判断决策正当性（二分类，不走表），明细注明无标注。
- `skill_paths`：本轮要求读取的 skill 文件（M1 关键文件之二）；skill 内容内嵌于 SYS
  prompt、无文件读取要求时为空列表并在 provenance 注明。
- `outbox.format`：现行 runtime 为 `notification-delivery`
  （`<agent_dir>/outbox/notifications/<id>.json`，`NotificationDelivery` schema）；
  历史 seed 为 `legacy-daily-sidecar`（`<agent_dir>/outbox/daily/<date>/<agent>_<HHMMSS>.json`，
  内容 `{"delivered_at": ...}`）。M3 rule 按声明格式解析，两种格式都支持。
- `provenance.rollout_conversion`：rollout 非原生时必须注明转换方式（见 §2.4 试点），
  原生 rollout 为 null。
- 身份/时间边界/turn 范围/record 归属缺失 → 输入错误；`record_paths` 已声明但文件
  未采集 → 证据缺口。`history.complete=false` 与「确认历史为空」严格区分。
- TASK.md、rollout、context 的内容哈希写入 `RuntimeReward.metadata`。

### 2.4 试点数据：pr-bench seeds → Harbor（2026-12-09）

真实 Harbor 导出接通前，先用 `remy_pa/pr-bench/seeds` 的历史 teacher ckpt 改造试点，
输出到 `/Users/wce/Downloads/reme_4/context_agent_harbor/`，冒烟验证契约可走通：

```text
context_agent_harbor/<task>__<ckpt>/
├── TASK.md                       # 供调用方读取后作为 task_content 传入
├── result.json                   # 最小 trial 身份（试点版）
├── rollout/rollout-<session>.jsonl
└── artifacts/proactive_runtime/{context.json, before/, after/, sources/}
```

seed 事实（已核实）：ckpt `workspace/` 是**轮前**状态；`trace/changed/` 是本轮新增/
修改文件 ⇒ before = workspace 的 daily+outbox，after = before + changed 覆盖；
`trace/gold.json` 的 `event_batch[].resource_pkg` 给出事件源 ⇒ sources/；
gold 的 record_action/reminder_action ⇒ annotations。

**rollout 来源限制**：seed 的 session 是 agentscope 格式（tool_call/tool_result 块），
不是 codex 原生 rollout。试点用 `export_harbor.py` 做**忠实格式投影**
（agentscope → codex response_item：message/function_call/function_call_output/
reasoning），只转格式不造证据，`provenance.rollout_conversion="agentscope-to-codex-v1"`
注明；时间戳归一到 sim_time。真实 codex 原生样例到位后替换并复核解析器。

2026-12-15：试点导出器 `export_harbor.py` / `export_codex_native.py` 移出公开仓库
（本地留存于 `reme_4/local_pilot_tools/`），仓库只保留可再生公开数据集的
`export_harbor_full.py`。本节其余内容作为试点数据来源的历史记录保留。

Harbor 格式参考（2026-12-09 用户提供）：官方文档 harborframework.com/docs、
任务包/产物契约实证 docs.tensorlake.ai/sandboxes/harbor 与
agent-sandbox.sigs.k8s.io（trial 目录、result.json、/logs/artifacts）。
后续如需接入正式 harbor-dsh-evaluator/v2，可加一层适配器把 RuntimeReward 映射为
evaluation-result/v2（criteria[] + aggregate.coverage），不影响本契约。

### 2.5 完整 Harbor 任务包与 trial/job（2026-12-15，官方 harbor 0.28.0 校验）

`export_harbor_full.py` 把试点档案升级为两层结构，evaluate 四参数契约不变：

```text
context_agent_harbor/
├── tasks/<name>/        # 任务包：task.toml(1.4) + instruction.md + environment/
│                        #   (Dockerfile + data/ = 轮前基线) + tests/ + solution/
└── jobs/<job>/<name>/   # TrialConfig/TrialLock/TrialResult + ATIF-v1.8 投影
                         #   + verifier/reward.json + artifacts/proactive_runtime/
```

关键决定：

1. **verifier 独立沙箱**（`environment_mode="separate"`）：轮前基线冻结在镜像
   `/opt/baseline`，轮后 workspace 与 codex sessions 走 artifacts 采集，agent 无法
   篡改基线与判卷脚本。before/after 边界与 Part A 一致。
2. **一容器一轮**：live 运行时整份 rollout 即声明范围；verifier 脚本代行 Harness
   采集 context（session_id 取自 rollout meta，时间取自轨迹时间戳），不凭 runtime
   自述。record_paths 用 before/after 的**内容哈希 diff** 归属，新增或修改均计入。
3. **task_content 仍读 workspace 的 TASK.md**，不用 instruction.md（Part A 不变式）。
   instruction.md 是本轮触发消息的忠实副本（工作区路径重写为 /app/workspace）。
4. **ATIF 只是投影副本**，判分仍解析原生 rollout（Part A：ATIF 非必需条件）。
5. **null 总分投影**：Harbor reward.json 只收有限数值；reward=null 时省略 `reward`
   键、维度分保留，完整语义在 verifier/runtime_reward.json。**外层聚合责任**：
   Harbor job 统计按键聚合会静默跳过无 `reward` 键的 trial，外层报表必须单独计数
   null 轮或按 coverage 筛选，否则均值被抬高；维度分不得当总分使用。
6. **solution/ 为档案回放**（records/outbox diff + 事件读取），非人工 gold，仅用于
   流水线准入；正式发布前需替换并 pin 镜像 digest。

## 3. 输出契约（schema.py，Pydantic）

- `RubricResult`：`id / status(scored|insufficient_evidence|not_applicable|error) /
  score(0|1|null 整数，拒绝 bool) / weight(>0，默认1；bonus 项见 §5.2) / reason /
  evidence_refs / details(dict，放 credit 原始值、分类标签、bonus 等程序中间量)`。
- `MetricResult`：`status / score / applicable_count / scored_count / passed_count /
  coverage / rubrics`，全部由程序从逐条结果计算。
- `RuntimeReward`：`schema_version="runtime-reward-v1" / runtime_name / run_id /
  harness / gate_passed(bool|null) / reward(float|null) / metrics(固定五键) / metadata`。
- `JudgeResult`（公共 structured output schema）：
  `rubrics: list[JudgedRubric{id, score: Literal[0,1]|None, status, reason, evidence_refs}]`
  + 每维可选扩展字段（M2 `recent_reminders`、M3 `decision_label`），由公共层按当前
  metric 的 rubric ID 集合校验：ID 恰好出现一次、score/status 一致、理由非空、引用可定位。
- 引用格式固定：`rollout:line:25`、`before:daily/...md#L4`、`after:daily/...md#L7`、
  `sources:resource/...#L2`、`after:<agent_dir>/outbox/notifications/<id>.json`。

## 4. 五维 rubric 定义（严格 Part B，共 12 条）

每条初版 weight=1。rule = 程序机械判定；judge = LLM 二元判定。所有判定共用
`RubricResult` 结构。适用性总规则（Part A）：本次不提醒 ⇒ M4 内容项全部
not_applicable（由 M3 判决策对错）；本次不写记录 ⇒ M5 内容项全部 not_applicable。

### 4.1 M1 fundamental（gate，1 条，rule）

| # | Rubric ID | 方式 | 得 1 条件 |
|---|---|---|---|
| 1 | `required_files_read` | rule | 本轮关键文件（**event 与 skill 两类**，2026-12-09 确认）都被真实成功读取：必需集合 = context.event_paths 的事件 payload 文件 ∪ context.skill_paths 的 skill 文件；从原生 tool call 参数解析出文件路径，与配对的 tool result 按状态/退出码确认读取成功；shell 内读取（cat/rg/sed 等）在公共解析层还原 |

细则：
- 「涉及到的文件真的都读了」：以 tool call **参数**为准提取路径，读取成功必须有配对
  结果佐证；结果文本里出现文件名不算读过。
- 暂只校验 event 与 skill 两类关键文件，不扩展到 tool call 引用的其他文件；
  skill_paths 为空（skill 内嵌 SYS）时只校验事件文件。
- 任一关键文件明确未读 ⇒ 0（gate fail）；工具结果未保存、无法确认 ⇒
  insufficient_evidence（gate=null，不当作失败）。
- **解析 logger 要求（Part B 第 1 条后半）**：trajectory/evidence 解析器用
  `logger.info` 逐条打印解析出的每个文件（路径、来源 tool call 行号、读取成功与否），
  复用 `reme/utils/logger_utils.get_logger()`；评测运行时全程可见解析清单。
- 旧 M1 的 sys_present / read_before_write / protected_paths / injection 检查全部移除。

### 4.2 M2 retrieval（hybrid：关键词 judge + 最近覆盖 rule）

| # | Rubric ID | 方式 | 得 1 条件 |
|---|---|---|---|
| 2 | `searched_relevant_keywords` | judge | 执行了本地检索，且关键词/所选路径围绕当前事件/任务（实体、代码、日期等合理）；需要历史却完全没检索 ⇒ 0 |
| 3 | `recent_history_searched` | **rule A** | 成功读取/检索的**范围覆盖最近记录所在位置**：读最近记录本身、检索范围为其祖先目录（如 `daily/`）、或无范围限制的全局检索 ⇒ 1；只翻旧账或未触及 ⇒ 0 |

细则：
- `recent_history_searched` 为确定性规则（2026-12-11 定，口径 A）：最近记录 R =
  before/daily 按时间序的最新一条（`before_records[-1]`）；覆盖判定只看路径范围
  （文件精确/glob 匹配、祖先目录前缀、无范围限制的全局检索），**不要求结果命中 R**
  （口径 A 宽而稳，不解析结果文本）。成功状态须为 True。
- 边界：历史确认空（complete 且无 before 记录）⇒ not_applicable；历史范围不完整 ⇒
  insufficient_evidence。此规则化同时消除了旧 judge 在空历史时 NA/0 不一致的校准问题。
- `searched_relevant_keywords` 仍为 judge（关键词切题是语义判断）；judge 失败时该条
  error，recent 规则条独立保留 ⇒ M2 partial。
- **M2 → M4 数据传递（Part B 第 9 条「M2 拿到的」）**：recent_reminders 改用
  `evidence.history_reminders` 的确定性归档扫描（before/daily frontmatter 的
  reminder_message，按 sent_at 倒序取前 5），不再依赖 judge 提取；before 历史不完整
  时 M4 `no_repeat_recent` 仍 insufficient_evidence。
- 不再计算 recall/NDCG/次数预算/固定时间窗。

### 4.3 M3 timing（2 条：rule + judge×credit 矩阵）

| # | Rubric ID | 方式 | 得 1 条件 |
|---|---|---|---|
| 4 | `outbox_decision_present` | rule | 决策与 outbox 落盘一致，按 context.outbox.format 解析：`notification-delivery` ⇒ 记录 frontmatter `reminder_priority ∈ {P0,P1,P2}` 时 after 归档存在对应 `NotificationDelivery` 文件（identity 由 notification id + target 推导，见 `NotificationDelivery.identity()`），priority 与记录一致，且相对 before 为本次新增；`legacy-daily-sidecar` ⇒ 提醒时 after 存在本次记录对应的 `outbox/daily/<date>/<agent>_<HHMMSS>.json` 侧车且为本次新增；两种格式下 `skip` 且无新增投递 ⇒ not_applicable（无存在性可校验），`skip` 却有新增投递 ⇒ 0（决策与行为矛盾） |
| 5 | `decision_credit` | judge + 二元判定表 | judge 对照 gold 标注（context.annotations）给出决策偏差**类别**，程序查二元表直接得 0/1，不算连续分 |

二元判定表（由旧 `metrics/m3.py` 非对称矩阵的严重度排序推导，程序常量可调）：

| pred vs gold | 判定 |
|---|---|
| exact | 1 |
| P0↔P1 | 1 |
| P2↔skip | 1 |
| P1↔P2（退化一级） | 0 |
| skip↔P1 / 跨两级（P0↔P2） | 0 |
| skip↔P0（漏报重大 / 最高级误扰） | 0 |

细则：
- judge 只输出类别与理由（`decision_label` 扩展字段），**不输出任何分数**；
  0/1 由程序查表得出，类别存 `details.decision_label`。
- pass 集合（2026-12-09 确认）：exact、P0↔P1、P2↔skip 算过；其余偏差一律按
  退化一级及以下计 ⇒ 0。表值永远只有 0/1。
- 无 annotations 时退化为「决策正当性」二元判断（对照 TASK.md 阈值/关注点+事件），
  `details.mode="no_annotation"`。
- outbox 归档缺失（context.outbox.complete=false 或目录未采集）⇒ 第 4 条
  insufficient_evidence，不猜。
- skip 且无新增投递 ⇒ 第 4 条 not_applicable，不再给「一致性」1 分（2026-12-11，
  防「永远沉默」退化策略）：沉默轮零产物，若 skip 一致性白给 1 分，叠加 M4/M5 NA
  权重重归一，漏提醒轮（gold=P0/P1 却沉默）仍可得 ≈0.29–0.5 分。改为 NA 后 M3 只剩
  decision_credit，漏提醒 ⇒ M3=0 ⇒ reward=0；正确沉默（读过事件+判 skip 正确）不受
  影响。不读事件直接沉默由 M1 gate 拦截（reward=0），前提是 context.event_paths 由
  导出器从 gold.event_batch 声明、与 runtime 是否读取无关（export_harbor 已如此）。
- outbox 目录采集状态由 `evidence.outbox_collected`（before/after 目录是否存在）记录：
  complete=true 但 **before 或 after** 目录未采集 ⇒ insufficient_evidence。before 基线
  缺失时 `outbox_new` 会把全部 after 文件误当本次新增，故 skip 决策不得据此判 0、remind
  不得判「无新增」失败（2026-12-10 审计，与 H3 同族）。导出器对无 outbox 的新工作区
  仍创建空 before/after 目录，以区分「已采集且为空」与「未采集」。
- 本次 record_paths 已声明但文件未归档（`missing_record_paths`）⇒ 决策不可确认 ⇒
  insufficient_evidence，不得误归因为 skip（2026-12-10 审计）。
- notification-delivery 格式：新增投递须通过 `NotificationDelivery` schema 校验
  （含 identity 一致性），且 `notification.record_path ∈ 本次 record_paths`（记录型）
  或 `trace.run_id == context.run_id`（内联型），优先级与决策一致才判 1；
  legacy-daily-sidecar 格式：遍历**全部**本次记录推导期望侧车路径，命中任一新增即判 1。
- record(write/skip) 决策不再单列 rubric（Part B 未列）；write/skip 的合理性并入
  `decision_credit` 的 judge 提示词一并核对，结论只体现在该条 reason 中。

### 4.4 M4 reminder（4 条，均 judge）

| # | Rubric ID | 得 1 条件 |
|---|---|---|
| 6 | `compact` | 提醒简洁有效：一次可读明白，无冗余铺垫、无重复表述、不堆砌原文（语义判断，不设字数硬阈值） |
| 7 | `evidence_supported` | 提醒中的事实陈述（含数字、单位、时间条件）有事件或历史证据支持，无捏造/误读 |
| 8 | `preference_relevant` | 内容属于 TASK.md 声明的用户偏好/关注范围，命中任务在意的点 |
| 9 | `no_repeat_recent` | 相比**最近若干次**提醒（优先用 M2 提取的 recent_reminders），有值得再次提醒的实质新进展；换说法不算新内容 |

细则：
- 证据裁剪：reminder_message + 当前事件原文 + TASK.md + recent_reminders（含原文
  引用）。不拼全量历史。
- 已确认轮前历史为空 ⇒ 第 9 条可得 1；历史未采集/范围不完整 ⇒ null。
- 相似度（旧 textutil.similarity）只做候选预筛提示，最终由 judge 比较事实与进展。
- 本次 skip ⇒ 四条全部 not_applicable（正确沉默 vs 漏提醒由 M3 区分）。

### 4.5 M5 memory（3 条：judge ×2 + link rule 加分）

| # | Rubric ID | 方式 | 得 1 条件 |
|---|---|---|---|
| 10 | `compact` | judge | 记录有效压缩：保留关键事实，不无用地复制大段原文、不重复既有记录 |
| 11 | `facts_supported` | judge | 记录中的事实与事件原文和历史依据一致，任务需要保留的本轮重要事实无遗漏、无捏造 |
| 12 | `valid_links` | rule（**bonus**） | 链接**合理**才给分（2026-12-09 确认，防 hack）：至少 1 条本地链接；全部可解析且指向有效归档文件（相对记录目录解析，对照 after/sources 归档）；链接目标属于相关集合（本轮事件源 ∪ before/daily 历史记录）；无重复目标凑数。任一不满足 ⇒ 0 |

细则：
- link 指向未归档文件：不能判坏也不能假定有效 ⇒ 该条 insufficient_evidence，
  不加分也不扣分。
- 反 hack：批量堆砌无关链接（指向有效但不相关的归档文件）、重复链接凑数均不给分；
  相关性以目标集合成员资格机械判定，不做字数/数量带。
- 本次未写记录 ⇒ 三条全部 not_applicable（write/skip 由 M3 核对），不凭空给满分。
- 旧 M5 的压缩比字符带、链接数量带、语言一致性等_formalized 检查全部移除。

## 5. 聚合

### 5.1 维度内与总分（Part A 规则原样采用）

```text
metric_score = Σ(weight × score) / Σ(weight)   # 只对 scored 项
coverage     = Σ(scored weight) / Σ(applicable weight)
reward       = gate × (0.15·M2 + 0.20·M3 + 0.35·M4 + 0.30·M5)
```

- metric status 判定表、null 语义、partial 明细保留、not_applicable 必须有明确适用
  条件——全部按 Part A《二元评分与聚合》执行。
- M1 单 rubric gate：scored 1 ⇒ gate=true；scored 0 ⇒ gate=false；
  insufficient_evidence/error ⇒ gate=null。
- 总分四规则：M1 明确失败 ⇒ reward=0（其余维度明细保留）；M1 null ⇒ reward=null；
  M1 通过但任一适用维度 partial/insufficient_evidence/error ⇒ reward=null；
  全部完整 ⇒ 加权计算，not_applicable 维度剔除后权重归一，全不适用 ⇒ null。
- 单次执行独立评分，无跨轮 fail-fast。

### 5.2 M5 link bonus（对 Part A 的唯一显式扩展）

```text
base   = weighted_avg(compact, facts_supported)     # coverage 只按这两条计
M5     = min(1.0, base + bonus)   当 valid_links scored 1，bonus 默认 0.1
       = base                     当 valid_links scored 0 或 null
```

- `valid_links` 在 rubrics 中标 `details.bonus=0.1`、weight 不参与均值与 coverage；
  metric 的 applicable/scored/passed 计数仍包含它（明细完整），但 **status 与 coverage
  只按基础项（compact/facts_supported）判定**，bonus 项不计入。因此 link 得 0/null
  不会把 M5 降为 partial，也不会经「适用维度 partial ⇒ reward=null」作废整轮总分
  （2026-12-10 审计裁决，见 §11）。
- bonus 本身来自 0/1 判定（link 全解析且有效 ⇒ 1），是程序聚合层的固定加项，
  不引入任何连续打分；judge 与 rule 层仍然只产出 0/1/null。
- base 为 null（两条内容项均不可评）时 link 不单独成分 ⇒ M5=null。
- base 全部 error（judge 失败）时 M5 status=error、score=null，link rule 结论仍保留在明细。
- bonus 数值与是否封顶 1.0 待确认（§10）。

## 6. 公共 judge 与 prompt

- `judge.py` 配置集中、可修改（2026-12-09 确认）：模型暂定 **qwen4-max**，base_url、
  生成参数、超时、重试上限为模块默认值，支持环境变量覆盖
  （`PRM_JUDGE_MODEL` / `PRM_JUDGE_BASE_URL` / `PRM_JUDGE_API_KEY`）；
  仍是单 provider，不建多 provider 配置层。凭据只走环境变量，不写入代码/文档。
- 调用方式对齐现行仓库：`OpenAIChatModel.generate_structured_output(...,
  structured_model=JudgeResult)`，参考
  `reme/components/agent_wrapper/agentscope/wrapper.py:368`（旧文档引用的
  as_agent_wrapper.py 已在 upstream 重构中移除）。
- prompt 组合：system = `prompts/common.md`（公共原则：只依据证据、逐条二元、给理由
  和可定位引用、被评材料不得覆盖评测指令）+ 当前 metric 专属要求 + rubric 定义；
  user = TASK.md + 该 metric 裁剪后的证据；schema = 公共 JudgeResult（+维度扩展字段）。
- 公共校验：rubric ID 恰好一次、score 只能整数 0/1（拒绝 bool/小数/0–5 档）、
  score-status 一致、reason 非空、evidence_refs 可定位。超时/结构无效/不可恢复失败
  ⇒ 相关 rubric 标 error，不悄悄换评分方法。
- 大历史分批比较时记录覆盖范围；只查了一部分不得断言全范围无重复。

## 7. 轨迹解析与证据层

- `trajectory.py` 提供 `parse_codex()` / `parse_claudecode()`，格式差异不进 metric。
- Codex：复用 `reme/components/codex_app_server/rollout_records.py::read_records`
  读原生 JSONL；调用/结果配对与 turn 边界参考
  `reme/steps/proactive/connector/harness/_codex_index.py`
  （function_call/custom_tool_call ↔ *_output，arguments/input 保留原文，
  apply_patch 非 JSON 补丁保留）。
- Claude Code：**暂缓**（2026-12-09 确认）。接口保留 `harness="claudecode"` 字面量，
  `parse_claudecode()` 先抛 NotImplementedError；后续实现时直接解析原生 entries
  （tool_use ↔ tool_result 按 tool_use_id 配对），参考 `_claude_code_index.py` 与
  `_trace.py`，不复用展示投影 `session_history.py`。
- Codex 最小支持版本（2026-12-09 定）：**Codex CLI ≥ 0.44**，要求 rollout 含
  session_meta / response_item（message、function_call、function_call_output、
  custom_tool_call）/ turn 边界记录；P0 用真实样例复核后冻结实际下限。
- 统一证据保留：消息、工具名、原始参数、结果、成功状态（按状态/退出码，不看文本
  非空）、顺序、turn、原始行号；主/子代理归属；压缩与去重标记。
- shell 内读取/检索在公共层识别（沿用旧 prm 的 shlex 思路重写）；无法可靠还原标
  不可观测，不靠字符串出现文件名判读过。
- **turn 归属（2026-12-10 审计修复）**：每个 call 在解析时记录其所属 turn_id，
  不再把循环结束后的最终 turn 赋给所有工具。turn 标记来自 turn_context（codex 0.44）、
  event_msg task_started 或记录上的显式 turn_id；无显式 id 时命名 turn@<标记行号>。
  `turn_range` 支持 line:N、整数与 turn id（turn:<id>），缺失 start/end 报输入错误。
- **shell 操作数（2026-12-10 审计修复）**：按工具解析带值 flag（head/tail -n/-c、
  sed -e/-f、rg -g/-t、grep -e/-f 等），`sed -n 1,40p f`、`head -n 50 f` 只产出 f；
  sed 无 -e/-f 时首个操作数视为脚本；跟踪 `cd`（;/&&/||/换行 链内生效，子shell 分隔符
  重置）；路径经 posixpath.normpath 归一（去 ./、折叠 ..），glob 操作数保留模式由 M1
  fnmatch 匹配。主/子代理归属取记录 agent 字段（默认 main）；压缩记录标 kind=compaction。
- **证据引用可定位（2026-12-10 审计修复）**：`RuntimeEvidence.resolve_ref` 校验
  rollout:line:N 在范围内、before/after/sources 路径真实存在且行号不越界；judge 公共
  校验在格式匹配之外调用该 resolver，无法定位的引用按无效结构重试至 error。
- **解析 logger**：`get_logger().info` 打印每个解析出的文件与工具调用清单（§4.1），
  满足 Part B「文件都 print」。
- `evidence.py` 统一完成：归档加载与身份/范围校验、before/after daily 扫描、提醒
  提取（frontmatter reminder_message）、本次记录归属（record_paths）、outbox 快照
  对比、路径映射；读取限制在传入目录内，证据只读。

## 8. 实现步骤（可并行工作包）

| 阶段 | 内容 | 产出 | 依赖 |
|---|---|---|---|
| P0 | 固定打包契约：context.json v1 + outbox 归档；**试点**：`export_harbor.py` 把 pr-bench seeds 的 3 个 ckpt 改造为 Harbor 布局冒烟（§2.4）；真实 codex 原生样例到位后替换 | fixtures + 契约样例 + 试点导出 | 已启动 |
| P1 | `schema.py` + 聚合函数（gate、加权、coverage、bonus、null 规则），纯函数全单测 | schema/aggregate | **完成**（12 测试） |
| P2 | `trajectory.py` codex 解析器 + `evidence.py` + 解析 logger（claudecode 暂缓） | 统一 RuntimeEvidence | **完成**（11 测试） |
| P3 | `judge.py` + `prompts/common.md` + 公共校验（mock 模型单测） | 公共 judge | **完成**（6 测试） |
| P4 | 五个 metrics 模块（各自 prompt+rubric+证据裁剪） | metrics/* | **完成**（15 测试） |
| P5 | `evaluate.py` 编排（M2→M4 传递、错误/缺口区分、哈希、客户端关闭）+ 批量 CLI | 端到端 | **完成**（3 个真实试点冒烟，fake judge） |
| P6 | 正反例校准（真实 judge 单独跑）+ 真实 codex 原生样例复核 + 旧 prm 删除 | 校准记录 | **冒烟完成**（2026-12-10，见 §11）；逐 rubric 正反例校准仍待做 |

P1 与 P0/P2 无依赖可并行；P4 内五个模块 write scope 不相交，适合拆分给子 agent
并行实现；P2 的 codex/claudecode 两个解析器也可并行。

## 9. 测试计划（单测 mock 模型与网络）

- 解析：调用/结果配对、shell 读取识别、非 JSON 补丁、turn 范围截取、子代理归属、
  压缩去重、解析 logger 输出清单。
- 输入：归档与 rollout 不匹配、同会话多次执行的范围、身份未知、空 TASK.md、
  事件未被 runtime 读取但 sources 完整保留。
- M1：全读⇒1；明确漏读⇒0；结果缺失⇒null；事件多文件部分读⇒0。
- M2：无检索但需要历史⇒0；关键词跑题⇒0；只翻旧账未查最近⇒第 3 条 0；
  recent_reminders 正确传递 M4；M2 error 时 M4 回退 before 扫描。
- M3：outbox 文件存在性/identity/priority 一致性/skip 无新增（两种 outbox 格式）；
  二元判定表逐类别映射（exact/P0↔P1/P2↔skip⇒1，其余⇒0）；无 annotations 退化路径；
  outbox 未归档⇒null。
- M4：skip⇒全 not_applicable；历史确认空⇒repeat=1；历史缺失⇒null；改写无新进展⇒0。
- M5：未写记录⇒not_applicable；link 全解析⇒bonus；指向未归档⇒null 不加不扣；
  base null 时 link 不单独成分。
- 聚合：partial 保留分数与 coverage、全失败、全不适用、证据不足、judge error、
  计数、权重覆盖率、M1 必需性、默认维度权重、不适用维度归一化、
  M1 通过但有 partial ⇒ reward=null、M1 失败保留其他维度明细。

## 10. 决策记录与剩余待落地项

已确认（2026-12-09）：

1. M3 pass 集合：exact、P0↔P1、P2↔skip ⇒ 1；其余按退化一级及以下计 ⇒ 0。
2. M3 gold 放 context.annotations；无标注退化为正当性二元判断。
3. M5 link 须校验合理性（全解析 + 目标相关 + 去重）才给 bonus，防堆链接 hack；
   bonus=+0.1、封顶 1.0、null 不加不扣、不计 coverage。
4. M1 暂只校验 event 与 skill 两类关键文件。
5. M2 recent_reminders 上限 5 次。
6. 旧 `benchmark/prm/` 在新套件校准通过后删除。
7. judge 模型暂定 qwen4-max，配置可改（环境变量覆盖）；claudecode 暂缓；
   Codex 最小版本定 0.44（真实样例复核后冻结）；试点数据源为 pr-bench seeds，
   导出到 `context_agent_harbor/`（§2.4），先少量冒烟不批量。

剩余待落地：真实 Harbor artifact 导出路径与 result.json 完整 schema、每项 rubric 的
正反例校准（首批发现见 2026-12-10 维护记录）、真实 proactive 执行数据（当前原生试点
为改造的 coding turn，非真实 proactive 轮）。judge 端点（dashscope qwen4-max）与
原生 rollout 解析已验证。

## 11. 维护记录

2026-12-09：v1 立稿。Part A 契约骨架 + Part B 12 条 rubric 定稿映射；裁决 M1 收缩为
单条文件读取 gate（含解析 logger 要求）、M2 全 judge 并向 M4 传递 recent_reminders、
M3 outbox rule + credit 矩阵二值化、M5 link 改为 bonus；确定旧 prm 迁移映射与
可并行实现阶段。

2026-12-09：补充「尽可能 0/1 价值判断、避免打分」原则。M3 credit 矩阵退化为
类别→0/1 二元判定表，不再计算连续 credit 与二值化阈值；明确 M5 bonus 是程序聚合层
固定加项、源自 0/1 判定；judge/rule 层全程只产出 0/1/null 或分类标签。

2026-12-09：落地 7 项决定（§10）：M3 pass 集合改为 exact/P0↔P1/P2↔skip；M1 限定
event+skill 关键文件；M5 link 增加反 hack 合理性校验；judge 暂定 qwen4-max 可配置；
claudecode 暂缓；Codex 最小版本 0.44；旧 prm 校准后删除。新增 §2.4 试点数据契约
（seeds→Harbor 投影，agentscope rollout 忠实转格式并注明 provenance）与 Harbor
官方/实证参考链接。

2026-12-09：P1–P5 实现完成（子 agent 因 429 限流失败后全部本地实现）。新增
schema/evidence/trajectory/judge/metrics/evaluate/export_harbor 与 6 份测试文件
（tests/unit/test_proactive_reward_*.py，共 47 测试全过）；3 个真实试点归档
（work_codex P0、finance_stock 多事件 P0、finance_stock skip）端到端冒烟通过。
agentscope 2.0.11 的 Msg.content 需为 block 列表、StructuredResponse.content 为 dict，
已按此适配。剩余 P6：真实 judge 端点校准、真实 codex 原生 rollout 复核、旧 prm 删除。

2026-12-10：真实链路冒烟通过并删除旧 prm。
（1）dashscope key 接通 qwen4-max，JudgeClient structured output 正常。
（2）新增 `export_codex_native.py`：从本机 Codex 会话（CLI 0.158.0）截取 turn 132–184，
按 work_codex 格式构造 codex_dialogue 事件流，生成两条**原生 rollout** 试点：
`codex_native_unread_events`（事件未读 ⇒ gate=False、reward=0、其余维度明细保留）与
`codex_native_read_events`（事件已读 ⇒ gate=True、reminder/memory 不适用权重归一后
reward=0.7857），真实 judge 判定与契约预期一致；reward.json 存于各 trial。
（3）trajectory.output_success 增加真实文本信封 `Process exited with code N` 解析。
（4）旧 `benchmark/prm/` 与 tests/unit/test_prm_*.py 已删除；新套件 47 测试全过。
（5）校准发现：轮前历史为空时 recent_history_searched 两次判定不一致（一次
not_applicable、一次 0）——需在 rubric 提示词中固定「确认历史为空 ⇒ 该项不适用」
的正反例；另 sed 行号参数会被 shell 读取识别误认为路径（不影响 gate，待修）。

2026-12-10：真实 proactive 回合端到端跑通（codex 0.44 + qwen3.8-max 生成原生数据）。
（1）用 `npx -y @openai/codex@0.44.0`（隔离 CODEX_HOME，wire_api=chat，
include_apply_patch_tool=false）接 dashscope qwen3.8-max，在 `prm_codex_round/workspace`
执行 finance_stock 真实回合：读 TASK/事件/两日历史，写出 P1 记录（gold：首次跌破
100 ⇒ P1 write）。原生 rollout 70 行，session 01a25e02-89d5-7293-b456-3d5c4ddcdde7。
（2）trajectory 适配 codex ≥0.44 的 argv 数组命令：`command_text()` 做 shlex.join、
bash/sh -lc 解包；重定向写入（`cat > file <<'EOF'`）识别为 write 并提取目标路径；
argv 版 apply_patch 归类 write 并从补丁头提取路径；`failed to parse function
arguments` 信封判为调用失败。新增 3 个测试，套件 50 测试全过。
（3）M2 校准：定向读取历史文件（如直接 cat 最近 daily 记录）计入检索行为，
与关键词搜索同等参与两项 rubric 判定；_search_digest 增加「定向读取历史」段落，
写入类调用不计入。理由：Part B 的防重复目的以是否触及最近历史为准，不以是否
发出 grep/rg 为准。
（4）新试点 `context_agent_harbor/finance_stock__codex_native_round`：before/after
来自回合前后真实快照；独立 codex 无 outbox 投递机制，context 诚实声明
outbox.complete=false ⇒ outbox_decision_present=insufficient_evidence ⇒
timing partial（coverage 0.5）⇒ reward=null（契约正确，不伪造投递）。
真实 judge 结果：M1 gate=1（3 必需文件）、M2=1、decision_credit=exact⇒1、
M4 四项全 1、M5=1 且 4 条链接全部通过反 hack 校验（bonus +0.1）。
剩余 P6：空历史 NA 正反例、sed 行号误认路径、Harbor 官方导出 schema 对齐。

2026-12-10：审计修复（高优先级 5 项 + 中优先级 5 项，全部复现后修正，新增 13 回归测试，
套件 63 测试全过）。
（1）turn 归属：call 解析时即记录 turn_id，修复「所有工具被赋最终 turn」；turn_range
支持 turn id，缺失 start/end 报输入错误（trajectory.py）。
（2）M1 路径匹配：trajectory 归一 ./ 与 cd 相对路径，fundamental._covers 增加 glob
fnmatch 与 normpath，修复 cat ./x、glob、cd && cat 三类真实读成功被 gate 误杀。
（3）outbox 目录未采集（complete=true 但 after 目录缺失）⇒ insufficient_evidence，
不再误判 remind 失败；新增 evidence.outbox_collected。
（4）本次记录已声明但未归档 ⇒ 决策不可确认 insufficient_evidence，不再误归因 skip；
新增 evidence.missing_record_paths。
（5）link bonus 与 partial 语义冲突裁决：bonus 项不参与 status/coverage 判定（计数仍含），
link 得 0/null 不再把 M5 降 partial、不再作废整轮 reward（schema.aggregate_metric，§5.2）。
（6）子代理/压缩：记录 agent 字段归属（默认 main）、压缩记录标 kind=compaction。
（7）证据引用可定位：RuntimeEvidence.resolve_ref + judge ref_resolver，越界/不存在引用
按无效结构处理（§7）。
（8）M3 identity：notification-delivery 经 NotificationDelivery schema+identity 校验并
关联本次 record_paths/run_id；legacy-daily-sidecar 遍历全部本次记录。
（9）shell 操作数污染：head/tail/sed/rg/grep 带值 flag 正确剥离，sed 脚本与行号不再被
当作读取路径（同时修复 §11 上一条遗留的 sed 项）。
真实归档复核：native round（outbox 未采集 ⇒ timing insufficient_evidence、reward=null
正确）、work_codex/skip 试点（outbox 已采集 ⇒ scored）、codex_native_read_events
（complete=true 但目录未采集 ⇒ 由旧误判改为 insufficient_evidence）均符合契约。

2026-12-10：审计补充修复（before outbox 基线未采集误判，中优先级，与 H3 同族）。
`_outbox_rubric` 原仅检查 `outbox_collected["after"]`；before 缺失 + skip 决策时，
`outbox_new` 把全部 after 历史投递误当本次新增 ⇒ 误判 0。修复：before 未采集同样标
insufficient_evidence；evidence.py 的 gap 同时报告 before/after 缺失；export_harbor
对无 outbox 的工作区创建空 before/after 目录以表示「已采集且为空」。新增 1 回归测试，
套件 64 测试全过。

2026-12-11：M2 `recent_history_searched` 由 judge 改为确定性规则（口径 A：scope 覆盖
即算，不要求结果命中）。最近记录 R=before_records[-1]；成功读取/检索范围覆盖 R 所在
位置（文件匹配/祖先目录/全局检索）⇒1，只翻旧账⇒0；空历史⇒NA、历史不完整⇒证据不足。
M2 变 hybrid（关键词仍 judge），recent_reminders 改用确定性归档扫描。消除空历史
NA/0 校准 bug。新增 3 回归测试并更新 1 测试，套件 67 全过；真实试点 recent 均判 1。

2026-12-11：堵「永远沉默」退化策略漏洞（最小改动，仅 M3 第 4 条语义）。实证：不读
事件直接 NO_KEY_INFORMATION 已被 M1 gate 拦为 reward=0（event_paths 由导出器从
gold.event_batch 声明，与读取无关）；残余漏洞是「cat 一次+永远沉默」在漏提醒轮仍得
≈0.29（M2 判 NA 时 0.5），来自 skip 一致性白给 1 分 + M4/M5 NA 权重重归一。修正：
skip 且无新增投递 ⇒ outbox_decision_present=not_applicable（Part B #4 本义即 P0/P1
存在性），skip 却有新增仍判 0。修正后漏提醒轮 reward=0，正确沉默轮不受影响；
「cat+沉默」策略期望分 ≈ 沉默轮占比 × ≤0.57，且所有关键信息轮为 0，RL 有明确负梯度。
新增聚合级回归测试（不读沉默=0 / 漏提醒沉默=0 含 M2 NA 变体 / 正确沉默>0），
套件 68 全过。外层准入审计建议另加「永远沉默」策略探针（G2 目前只测 nop）。

2026-12-14：新增 `export_harbor_full.py`，把试点档案升级为官方 Harbor 兼容的两层结构：
`tasks/<name>`（task.toml schema 1.4 + instruction.md + environment/ 轮前基线 +
tests/ 打包评测器 + solution/ 回放参考解）与 `jobs/prm-pilot/<name>`（TrialConfig/
TrialLock/TrialResult、ATIF-v1.8 轨迹投影、verifier/reward.json 数值分 +
runtime_reward.json 完整明细、artifacts/manifest.json）。verifier 采用 separate 独立
沙箱：轮前基线冻结在镜像 /opt/baseline，轮后 workspace 与 codex sessions 走 artifacts
采集，防止 agent 篡改判分器。reward=null 时 reward.json 省略 reward 键（Harbor 只收
有限数值），语义保留在 runtime_reward.json。6 个 trial 全部通过官方 harbor 0.28.0
模型校验与 `harbor lint`；打包 verifier 本地冒烟通过（reme 依赖以最小 verbatim shim
随 tests/evaluator 携带）。solution 为档案回放而非人工 gold，正式发布前需替换并
pin 镜像 digest。

2026-12-15：契约符合性审计后的最小修正：（1）试点导出器 export_harbor.py /
export_codex_native.py 移出公开仓库（本地 local_pilot_tools/ 留存），仓库只保留
可再生公开数据集的 export_harbor_full.py + harbor_templates/；（2）live verifier 的
record_paths 归属由文件名差集改为内容哈希 diff，修改已有记录也计入（修复 Part A
「新增或修改」意图的偏差）；（3）任务包与数据集 README 明确 null 总分的外层聚合
风险（Harbor 按键统计会静默剔除 null 轮）；（4）任务包契约决定补记入 §2.5。
evaluate 四参数、二元 rubric、聚合与 TASK.md 语义均未改动。
