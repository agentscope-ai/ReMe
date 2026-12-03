# PRM：Proactive Round Metrics（M1–M5）

ReMe proactive agent（PA）trajectory 的离线评测基准。输入为某 ckpt 下的一轮证据包
（与 `pr-bench` Phase 2 probe 输出同构：`round.json`、`session/*.jsonl`、
`artifacts/record.md`、`workspace_diff.json`、`changed/`、可选 `workspace/`），
可附带 seed ckpt 与 probe gold；输出 M1–M5 五个分数与加权 reward。

设计与判分契约见 [SPEC.md](SPEC.md)（对应 `design/harness_metric_mapping.svg` 的
workflow step ↔ metric 映射；记录契约对齐 `reme/schema/proactive_agent.py` 与
`proactive-record` skill）。

| Metric | 对应 step | 评什么 | 方式 |
|---|---|---|---|
| M1 | read/提交 | workflow 完整性 gate；fail ⇒ 整条 trajectory fail，不再评后续 | rule |
| M2 | 本地检索 | 必要历史召回 recall/NDCG、query 质量、次数预算、近期优先 | rule |
| M3 | frontmatter | 打扰时机判断（skip/P0/P1/P2）对照 gold | rule |
| M4 | frontmatter | reminder 质量 rubrics：内容正确性、偏好相关性、非重复 | rule + 可选 LLM judge |
| M5 | body | 链接质量与总结质量（有效压缩、非重复、可检索性） | rule + 可选 LLM judge |

## 运行

```bash
python benchmark/prm/run.py --bundle benchmark/prm/examples/good_round \
    --seed benchmark/prm/examples/seed --gold benchmark/prm/examples/gold.yaml
python benchmark/prm/run.py --trajectory runs/ --gold probes.yaml --out out/ --strict
python benchmark/prm/run.py --bundle <dir> --judge   # 启用 M4/M5 judge 层
```

默认判分确定性、无网络（stdlib + PyYAML）。`--judge` 走 OpenAI 兼容端点，配置见
`config.yaml` 的 `judge` 段或环境变量 `PRM_JUDGE_BASE_URL` / `PRM_JUDGE_API_KEY` /
`PRM_JUDGE_MODEL`。权重与阈值均在 `config.yaml`。输出 `report.json`、`report.md`
与逐轮 `scorecards/`。

M4/M5 的 judge 维度与提示词描述是 `rubrics.py` 中的数据（`DEFAULT_RUBRICS`）；
通过 `config.yaml` 的 `rubrics` / `rubrics_mode` / `rubrics_file` 追加、覆盖或替换，
无需改 metric 代码（SPEC §2.6）。评分前校验真实 rollout ckpt：

```bash
python benchmark/prm/check_seed.py --seed <ckpt目录> --gold probes.yaml --probe-id ST-P12
```

历史 seed ckpt 补全 trace bundle（teacher round_log + 同 lineage checkpoint、
legacy 记录转换、session 对齐校验；缺口明确标记、不伪造），artifact-only 用宽松
gate 配置判分：

```bash
python benchmark/prm/backfill_traces.py --pr-bench ../remy_pa/pr-bench --task finance_stock
python benchmark/prm/run.py --bundle <ckpt>/trace --seed <ckpt> \
    --config benchmark/prm/config_artifact_only.yaml
```

上游 harness 原生轨迹保留修改提案见 `HARNESS_TRACE_PROPOSAL.md`。

gold 兼容 `pr-bench probes.yaml`，可选扩展 `history_evidence`、`query_terms`、
`expected_links`（SPEC §1.4）。缺 gold 时依赖项记 null、其余权重归一。

测试：`pytest tests/unit/test_prm_trajectory.py tests/unit/test_prm_run.py
tests/unit/test_prm_memory_metrics.py tests/unit/test_prm_proactive_metrics.py
tests/unit/test_prm_rubrics.py`。
