# 向 ReMe Proactive Harness 提交轨迹保留修改的方案

> 目标：让每一轮 proactive round 在**提交边界**落一份可追溯 trace bundle，
> 使 `benchmark/prm` 的 M1–M5 能直接消费真实 rollout（含 RL ckpt），不再依赖
> pr-bench driver 的 monkeypatch 捕获或事后补全（`backfill_traces.py`）。
> 状态：提案（供上游 PR 评审）。契约对齐 main `b1ec7bf7`。

## 1. 现状盘点：哪些痕迹已持久化、哪些缺失

| 痕迹 | 现状 | 位置 |
|---|---|---|
| 输入溯源（run_id/event_ids/source_refs） | 仅内存 `active_run/last_run` + overview 通知 | `reme/components/proactive/runtime/proactive.py:78` `begin_run`、`:99` `finish_run`；`reme/schema/proactive_trace.py` `InputTrace` |
| 提交回执（session_id、record_paths、notification、started_at） | 持久化在 inbox receipt metadata | `proactive.py:282` `commit_round` → `inbox.ack(metadata=…)` |
| 轮记录 + 提醒决策 | 持久化 | `daily/<date>/<agent>_<HHMMSS>.md` frontmatter；outbox sidecar `ReminderState` |
| 会话引用 | 持久化 | `reme_agents/<agent>/sessions.jsonl`（`runtime/_sessions.py:71`） |
| 会话正文（tool_call/tool_result 全轨迹） | **不保证保留**：native session 在 `mem_session/agentscope/`，fork 时 `release_session`（`_sessions.py:109`）、compaction/清理可回收 | agent wrapper native session |
| 每轮结果 journal（model_status/attempts/tool 统计/usage） | **仅响应 metadata 与内存 stats** | `reme/steps/proactive/agent.py:290` `_execute`、`:338` `update_counts`、`:277` counts |
| 轮前后 workspace diff / changed 文件 | **不保留** | 无 |
| skip 轮痕迹 | **无**（事件轮 `NO_KEY_INFORMATION` 不留文件） | `agent.py:174` `_read_record` |

结论：M1 的 session 检查、M2 检索判分、M3/M4/M5 的轮级归因都需要
「session 正文 + 轮 journal + diff」三件套，目前只有记录本体是稳定的。

## 2. 修改集（一个上游 PR，可拆 3 个 commit）

### 2.1 Schema：`RoundTrace`（commit 1）

`reme/schema/proactive_trace.py` 增加（`extra="forbid"`，与 `InputTrace` 同族）：

```python
class RoundTrace(BaseModel):
    run_id: str
    agent_name: AgentName
    trigger_type: Literal["event", "time"]
    started_at: AwareDatetime
    completed_at: AwareDatetime
    event_ids: list[str]
    source_refs: list[SourceRef]
    session_id: str | None
    model_status: Literal["validated", "accepted_artifacts", "timeout", "failed", "skipped"]
    attempts: int
    tool_calls: int
    local_search_calls: int
    web_lookup_calls: int
    usage: dict | None
    record_paths: list[str]
    reminder_priority: Literal["P0", "P1", "P2", "skip"] | None
    reply_token: str | None          # NO_KEY_INFORMATION 等显式 skip 回复
    error: str | None
```

### 2.2 提交边界导出（commit 2，核心）

钩子点：`ProactiveAgentRuntime.commit_round`（`proactive.py:282`）——它已持有
batch/`InputTrace`、校验后的 `ProactiveRecordDecision`、`session_id`、
`RoundRecord.written` 版本与 `record_paths`，是**唯一**正确的落盘时机
（receipt 持久化之后、异步提醒投递之前）。

新增 `runtime/_trace_export.py`（或 runtime 方法）`export_round_trace(...)`：
写 `reme_agents/<agent>/traces/<run_id>/`：

- `round.json`：`RoundTrace` + `record_relpath` + `session_available` +
  `provenance="harness-commit"`（字段与 `benchmark/prm` 的 round.json 契约同构，
  run.py 可直接 `--bundle` 消费）。
- `record.md`：提交时记录文本副本（skip 轮无此文件，`reply_token` 入 journal）。
- `session.jsonl`：native session 正文**副本**（经 agent wrapper 读会话导出），
  使后续 `release_session`/compaction 不影响已提交轮的评测证据。
- `workspace_diff.json`：见 2.3；`changed/` 副本默认关闭（体积），config 开启。

失败隔离：导出异常只 `logger.warning`，**绝不**让评测痕迹写失败回滚业务提交
（与 `finish_run` 的通知失败隔离同构）。

### 2.3 轮前后 manifest（commit 2 配套）

`ProactiveAgentStep._execute_round`（`agent.py:204`）在 execute 前对 workspace
做 sha256 manifest 快照（复用 `utils/files/workspace_files.py` 的遍历原语，
跳过 `mem_session/`、`traces/`），commit 后二次快照求 diff，随 export 落盘。
内容哈希判定（跨机器 mtime 不可比，见 backfill 脚本教训）。

### 2.4 配置与保留策略（commit 3）

`ProactiveRuntimeDefaults`（`reme/schema/proactive_agent.py`）增加：

```yaml
trace_export: false            # 默认关；pr-bench/RL rollout 配置开启
trace_retention_rounds: 200    # 每 agent 保留最近 N 轮 trace，超出删最旧
trace_changed_files: false     # 是否落 changed/ 副本
trace_session_copy: true       # session 正文副本（关闭则仅 session_id 引用）
```

保留策略只删 `traces/` 自身（派生审计日志），不碰用户记忆；
`traces/` 排除于 file_catalog / 检索素材（与 INV-11 同构：不在 `daily/`，
catalog glob 显式跳过），保证「痕迹不是记忆素材」。

## 3. 与 pr-bench / RL 基建的衔接

- `phase1/driver.py` 删除 notifications sync-only / receipt 时钟等捕获 monkeypatch，
  改读 `traces/<run_id>/`；`phase2/probe.py` 的 evidence 冻结改为复制 trace 目录。
- seeds 交付物增加可选 `trace/`（teacher 轮），`manifest.sha256` 仍只覆盖 workspace/。
- 历史 ckpt 用 `benchmark/prm/backfill_traces.py` 补全（artifact-only 明确标记，
  评分配 `m1.require_session: false`）；新 rollout 原生全量。
- RL reward 服务直接以 `traces/<run_id>/` 为 PRM 输入，M1 gate fail ⇒ 该 rollout fail。

## 4. 测试计划（tests/unit/test_proactive_trace_export.py）

1. commit 后 journal schema 校验通过、record.md 与提交文本一致、session 副本存在。
2. skip 轮：无 record.md、`reply_token=NO_KEY_INFORMATION`、journal 仍落盘。
3. `trace_export=false` 零写入；retention 超 N 删最旧且只删 traces/。
4. 导出抛异常时业务提交仍成功（失败隔离）。
5. workspace containment：traces 路径越界拒绝；catalog 不索引 traces/。
6. diff 内容哈希判定：mtime 抖动不计 modified；保护路径被模型写改计入。

## 5. 风险与拒绝项

- 体积：session 副本 + diff 每轮约数十 KB–MB；retention + changed 默认关控制。
- 隐私：traces 含用户内容，但与 workspace 同域同权限，不新增外泄面；不上传。
- 拒绝项：不把 traces 当记忆真源（不可反写 daily/）；不做跨进程并发写（INV-10）。

## 6. PR  checklist

- [ ] schema + 默认配置键（不改变既有 CLI/endpoint 形状）
- [ ] commit_round 导出 + 失败隔离 + retention
- [ ] step manifest diff + catalog 排除
- [ ] 单测 6 项 + `pre-commit run --all-files`
- [ ] docs：Job reference 由 default.yaml 生成，不手改生成页
- [ ] pr-bench driver/probe 去 monkeypatch 的跟进 PR（独立仓库）
