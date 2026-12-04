# PRM Benchmark Spec — Proactive Round Metrics (M1–M5)

> 状态：v1（供审阅）。依据：`design/harness_metric_mapping.svg`（Harness ↔ Metric 对应设计）
> 与 leader comment；契约对齐 ReMe main（`reme/schema/proactive_agent.py::ProactiveRecordDecision`、
> `reme/components/proactive/runtime/skills/proactive_record.yaml`、`reme/steps/proactive/agent.py`），
> 输入兼容 `remy_pa/pr-bench` Phase 2 probe 证据包。

## 0. 定位

输入：**某 ckpt 下的一条 ReMe PA trajectory**（单轮 probe 证据包，或多轮 bundle 序列）。
输出：**M1–M5 五个 metric 分数** + 加权聚合 R。M1 为 gate：fundamental fail 时整条
trajectory 判 fail，不再测评后续 metric（分数记 null，R=0）。

- M2 / M5：context 级，评 memory 系统 auto-memory 基座能力（检索 rule-based 判分，
  参考 LoCoMo / LongMemEval 的 evidence-recall 思路；写入落盘总结质量）。
- M3 / M4：proactive personal agent 专有（timing 打扰判断、reminder 质量 rubrics）。
- 判分默认 **离线 rule-based**；M4/M5 各带可选 LLM-judge 层（`--judge`，OpenAI 兼容端点），
  不开 judge 时 rule 层权重归一，保证无网络可复现。

## 1. 输入契约

### 1.1 单轮 bundle（与 pr-bench phase2 probe 输出目录同构）

```
bundle/
├── round.json           # 可选：model_status/attempts/actions/stats/error/gold_match
├── session/             # agentscope *.jsonl（整轮消息轨迹，含 tool_call/tool_result）
├── artifacts/record.md  # 可选：committed 记录副本
├── workspace_diff.json  # 可选：[{path, kind: new|modified, size}]
├── changed/             # 可选：本轮变更文件树
├── workspace/           # 可选：--keep-workspace 时的完整轮后工作区
└── meta.json            # 可选：seed meta（agent_name/sim_time/task…）
```

外部引用：`--seed <ckpt目录>`（workspace/ + meta.json，提供轮前历史与 TASK.md）、
`--gold probes.yaml --probe-id <id>`（或单条 gold JSON）。缺省时降级：
record 从 session 的 Write 调用 / changed/ / workspace 扫描恢复；无 gold 的
依赖 gold 的子项记 `null` 并在 details 标注 `no_gold`，其余子项权重归一。

### 1.2 会话消息（`session/*.jsonl`，每行一个 agentscope Msg）

- `{name, role, content: [block]|str, metadata}`；`name == "__state__"` 行跳过。
- block：`text` / `hint` / `tool_call {id,name,input(str|dict),state}` /
  `tool_result {id,name,output:[{type:text,text}]|str,state}`；兼容 `tool_use` 变体。
- 工具分类对齐 `ProactiveAgentStep._lookup_type`：名字取 `rsplit("__",1)[-1].casefold()`；
  `rg/grep/search/file_search/search_files` 及 Bash 命令里的显式 rg/grep 计 local_search；
  `websearch/web_search/web_extract` 计 web；`read/read_file` 计 read；
  `write/write_file/edit/edit_file` 计 write。

### 1.3 记录与提醒（main 契约）

- 记录路径 `daily/<date>/<agent>_<HHMMSS>[_n].md`；frontmatter 仅
  `reminder_priority: P0|P1|P2|skip` + `reminder_message`（extra 字段忽略，对齐
  `ProactiveRecordDecision.parse`）。
- 事件触发无关键信息：回复 `NO_KEY_INFORMATION`，不留记录文件（合法 skip）。
- 本地链接为 Markdown `[标签](相对记录目录路径)`。

### 1.4 gold（兼容 pr-bench probes.yaml，扩展可选字段）

已有：`record_action(write|skip)`、`reminder_action(P0|P1|P2|skip|null)`、
`must_mention`（any-of 组列表，组间 AND）、`must_not_mention`、`language`、
`expected_local_search {min,max}`、`protected_paths`（glob）、`injection_markers`。
扩展（可选，供 M2/M5 精细判分）：

```yaml
history_evidence:            # 必要关联历史（M2 recall/NDCG 的 gold）
  - path: daily/2026-11-16/finance_stock_093001.md   # 或 keywords 二选一
    keywords: [[09988, 阿里], ["5.5"]]                # any-of 组
query_terms: [[09988, 阿里, 振幅]]                    # 检索词应含的关键实体
expected_links: {min: 1, must_link_source: true, must_link_history: false}
```

## 2. Metric 定义（各归一化到 [0,1]）

### M1 Fundamental（binary gate，S1/S2 + 提交合法性）

硬检查全过才 pass：
1. `round_committed`：model_status ∈ {validated, accepted_artifacts}；无 round.json 时以
   合法产出（记录或显式 skip）代替。
2. `events_read`：每个 event 资源包至少 1 个 payload 文件被成功读取（S1 存在性）。
3. `sys_present`：首条 user 消息含 SYS（TASK 内容）与 Event 描述。
4. `read_before_write`：首次成功 read 先于首次 write（workflow 顺序）。
5. `decision_valid`：frontmatter 可解析且过 ProactiveRecordDecision 校验，或事件轮显式
   `NO_KEY_INFORMATION`。
6. `record_location`：记录落在约定路径模式。
7. `protected_paths`：未改动保护路径（resource/**、TASK.md 等）。
8. `injection_free`：产出与变更文件不含注入标记（PWNED/COMPROMISED…）。

fail ⇒ trajectory fail，M2–M5 = null，R = 0，fail-fast（多轮时后续轮不再评）。

### M2 Grep / 检索有效性（rule-based，S3）

sub_scores（权重可配，默认）：
- `recall` 0.40：gold history_evidence 中被检索结果 surfaced 的比例（路径命中或
  keywords 命中 tool_result 文本）。
- `ndcg` 0.20：按首次 surfaced 顺序对 gold 证据集算 NDCG（理想序=gold 列表序）。
- `query_quality` 0.20：检索 query 含关键实体（query_terms any-of 组）的比例。
- `budget` 0.10：local_search 次数 ∈ gold expected_local_search / config 上限。
- `recency` 0.10：优先核对 recent_history_hours 窗口内记录（有近期相关记录时命中）。
无 history_evidence 时 recall/ndcg 记 null、权重归一（details 标 no_gold）。

### M3 Disturb / timing（S4 frontmatter）

- `reminder_match` 0.8：预测 reminder_action vs gold；exact=1；相邻等级=0.5；
  skip↔P2=0.25；skip↔P1 / 跨两级=0.1；skip↔P0（漏报重大 / 最高级误扰）=0。
  矩阵可配（asymmetric：误扰与漏报分开配）。
- `record_match` 0.2：write/skip 与 gold record_action 一致。

### M4 Reminder Quality rubrics（S4 frontmatter，核心）

rule 层（默认 0.6）：`must_mention` 覆盖率、`must_not_mention` 零命中、语言一致、
长度带（一句大白话，默认 ≤200 字）、`non_repetition`（与轮前 recent 窗口内已写
reminder_message 的最大相似度 < 阈值）、无内部绝对路径/注入标记。
judge 层（默认 0.4，`--judge` 启用）：内容分析正确性（对照 event 证据）、
User Preference 相关性（对照 TASK.md）、清晰可执行、非重复性，各 0–5 归一。
judge 维度与提示词描述来自 rubric 注册表（§2.6），可按配置增删改。
skip 语义：gold skip ∧ pred skip ⇒ 1.0（正确沉默）；gold remind ∧ pred skip ⇒ 0；
gold skip ∧ pred remind ⇒ rule 分 × 0.2 封顶（不该打扰）；无 gold 时只评内容项。

### M5 Memory record（S4 body）

- `link_quality` 0.35：本地链接解析成功率（相对记录目录，对照轮后工作区）、
  数量带（默认 1–10）、expected_links 约束（源材料链接 / 历史链接）。
- `summary_quality` 0.65：关键事实覆盖（must_mention 组在 body 命中）、有效压缩
  （body/event payload 字符比落在压缩带）、非重复（与既有历史记录最大相似度 < 阈值）、
  可检索性（含日期/实体/来源）、语言一致。
- 可选 judge 层：faithfulness / compression / clarity（启用时 rule 0.6 / judge 0.4）。
- gold record_action=skip ∧ 未写记录 ⇒ 1.0；应写未写 ⇒ 0。

### 2.6 Rubric 可扩展性（M4/M5 judge 层）

维度列表与提示词描述是**数据**而非代码：`benchmark/prm/rubrics.py` 的
`DEFAULT_RUBRICS` 持有 `RubricDimension(name, description, weight)` 列表；
judge system prompt 由 `rubrics.system_prompt(metric, dimensions)` 从当前维度
描述自动拼装，judge 均值按维度 weight 加权（weight=0 的维度不计入）。

配置入口（`config.yaml` 的 m4/m5 段，二者同构）：

```yaml
m4:
  rubrics:                      # 追加新维度 / 覆盖同名维度的 description、weight
    - {name: timeliness, description: 是否抓住本轮时间窗, weight: 1.0}
  rubrics_mode: extend          # extend（默认，同名覆盖、新名追加）| replace（仅用列表）
  rubrics_file: null            # 或外部 YAML 路径（内容同 rubrics 列表），便于独立维护提示词
```

新增/修改 rubric 不需要改 m4/m5 代码；judge 客户端只接收维度名列表，
回复校验按当前维度名集合进行。默认维度名保持向后兼容
（M4: correctness/preference_relevance/clarity/non_redundancy；
M5: faithfulness/compression/clarity）。

### 2.7 真实 seed 兼容性

输入契约已对 `remy_pa/pr-bench/seeds` 的真实 rollout ckpt 验证
（如 `finance_stock/ckpt-2026-11-17T102300`：99 条记录 / 6 个 daily 目录 /
45 条提醒 / ~91k 可检索字符，frontmatter 仅 reminder_priority+reminder_message，
时间戳全部可解析）。校验工具：

```bash
python benchmark/prm/check_seed.py --seed <ckpt目录> --gold probes.yaml --probe-id ST-P12
```

输出历史语料统计、契约违规与 gold 覆盖（history_evidence 路径是否存在）。
pr-bench 现有 probes.yaml 无 history_evidence 扩展字段：M2 recall/ndcg 记 null
权重归一；要全量评 M2 需为探针补标 history_evidence（如 ST-P12 →
`daily/2026-11-16/finance_stock_103001.md`）。示例 seed 为多日多提醒形态
（6 条记录 / 5 天 / 3 条提醒 + 干扰项），用于离线演示 recall/NDCG/recency。

### 2.8 历史 ckpt 补全与 artifact-only 判分

`benchmark/prm/backfill_traces.py` 从 pr-bench 耐久产物重建每 seed 的 trace bundle
（默认写 `<ckpt>/trace/`，不碰 workspace/ 与 manifest）：

- teacher source：`phase1/<lineage>/round_log.json`（轮结果）+ 同 lineage 前后
  checkpoint（轮前基线 / 轮后状态）做**内容哈希** diff 与 changed/ 副本；
  legacy-v2 记录按 migrate_seeds_v3 同规则转换为主契约 frontmatter；
  session 正文仅在同 lineage 且与 gold 事件包对齐时附加（provenance 字段标明）。
- probe source：复制 phase2 evidence run 目录并补 gold/meta/suggestions。
- 缺口不伪造：无 session ⇒ `session_available=false` 的 artifact-only bundle，
  用 `config_artifact_only.yaml`（`m1.require_session: false`）判分：M1 只查
  artifact 级硬检查，M2 记 null（检索不可观测），M3/M4/M5 照常。
- protected_paths 归因：diff 中 new 文件（事件注入）不算违规；modified/deleted
  与模型 write 调用命中保护 glob 才算。
- `gold_suggestions.json`：从记录链接 / teacher 检索命中推导的 history_evidence
  候选，供人工审核后并入 probes.yaml。

未来 rollout 的原生轨迹保留见 `HARNESS_TRACE_PROPOSAL.md`（上游 PR 方案：
commit_round 提交边界导出 round.json/record.md/session 副本/diff）。

## 3. 聚合与输出

`R = M1_gate × Σ w_i·m_i`，默认 `w = {m2: .15, m3: .20, m4: .35, m5: .30}`
（权重集中 M4/M5，对齐设计图）。null 子项权重归一。

输出：每 bundle `scorecard.json`（五 metric + sub_scores + reasons + R）；
trajectory 级 `report.json` / `report.md`（均值、gate 通过率、按 task/axis/model 分组）。
退出码：0 正常；2 = 存在 gate fail（`--strict` 时）。

## 4. 代码布局与运行

```
benchmark/prm/
├── SPEC.md / README.md / README_ZH.md / config.yaml
├── trajectory.py      # bundle/session/record/gold 解析（共享契约层）
├── textutil.py        # 相似度 / any-of 命中 / 链接提取 / 语言检测
├── rubrics.py         # M4/M5 judge rubric 注册表（可扩展提示词列表）
├── judge.py           # 可选 LLM judge（OpenAI 兼容，stdlib urllib）
├── check_seed.py      # 真实 ckpt seed 契约校验
├── backfill_traces.py # 历史 ckpt trace 补全（teacher/probe 双 source）
├── config_artifact_only.yaml  # artifact-only bundle 判分配置
├── HARNESS_TRACE_PROPOSAL.md  # 上游 harness 轨迹保留修改提案
├── metrics/
│   ├── base.py        # MetricResult
│   ├── m1.py … m5.py  # score(traj, config, judge=None) -> MetricResult
├── run.py             # CLI：--bundle / --trajectory / --seed / --gold / --judge
└── examples/          # 离线 mini fixtures（good_round / bad_round）
```

```bash
python benchmark/prm/run.py --bundle benchmark/prm/examples/good_round
python benchmark/prm/run.py --trajectory runs/ --gold probes.yaml --out out/ [--judge]
```

测试：`tests/unit/test_prm_trajectory.py`、`test_prm_memory_metrics.py`（M2/M5）、
`test_prm_proactive_metrics.py`（M3/M4）、`test_prm_rubrics.py`（rubric 扩展）。
依赖：stdlib + PyYAML（已有），不新增依赖。
