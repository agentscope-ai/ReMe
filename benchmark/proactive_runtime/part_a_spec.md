# Proactive runtime 多维度 reward 评测方案

状态：设计草案，尚未实现。更新日期：2026-12-07。

本文件是后续讨论和实现的持续维护入口。修改直接更新对应章节，关键决定记录在末尾，
不为每次讨论新增一份方案。

## 评测目标

对一个 proactive runtime 的一次执行进行多维度评价，
输出五类 reward、逐条 rubric 的二元结论、理由和证据。
评测围绕 runtime 的任务、历史记忆、当前事件、执行轨迹和记忆产物展开。

一次执行可以包含多个消息、模型 turn 和工具调用，其范围由 context.json 明确。
轮前历史作为本次评分的上下文，不把 runtime 的所有历史运行混入本次 reward。
多次执行的 runtime 整体评价由外层逐次调用后汇总。

这里使用多维度 reward model 的定位，同时保留五维评分和聚合后的总 reward。
原始 rubric 只负责二元判断，权重、归一化和总分全部由程序计算。
总分参考原实现的 M1 gate 与 M2–M5 权重，五维明细仍独立保留。

| 部分 | 第一版约定 |
|---|---|
| 评测对象 | 一个指定 proactive runtime 的一次执行，明确对应的 rollout 范围 |
| 核心输入 | Harbor 数据路径、rollout 路径、TASK.md 字符串、Harness 类型 |
| 工作区历史 | 使用 Harbor artifacts 归档状态，以 daily/ 为主 |
| 轨迹解析 | 根据显式 Harness 类型解析 Codex 或 Claude Code 原生轨迹 |
| 公共 judge | 内部固定 AgentScope OpenAI 接口和 structured output |
| 各 metric | 维护自己的 rubrics、通过条件、聚合权重和专属 prompt |
| rubric 结果 | 满足为整数 1，不满足为整数 0，无法判断为 null |
| metric 分数 | M1 为基础 gate；M2–M5 对已评分 rubric 加权平均，同时返回权重覆盖率 |
| 总 reward | M1 gate × M2–M5 加权平均，默认维度权重沿用原实现 |
| 最终结果 | runtime 级总 reward、五维评分和完整明细，可序列化为 JSON |

## evaluate 的输入和输出

### 函数

```python
async def evaluate(
    *,
    harbor_data_path: str | Path,
    rollout_path: str | Path,
    task_content: str,
    harness: Literal["codex", "claudecode"],
) -> RuntimeReward:
    """根据归档证据，评价指定 proactive runtime 的一次执行。"""
    ...
```

| 参数 | 内容 | 用途 |
|---|---|---|
| harbor_data_path | 本次执行对应的 Harbor trial 结果目录 | 从 artifacts/proactive_runtime/ 加载历史、产物、执行元数据和事件证据 |
| rollout_path | 包含本次执行的原生 rollout JSONL 文件路径 | 在声明的执行范围内还原消息、工具调用、结果和最终回复 |
| task_content | TASK.md 的完整文本字符串 | 提供 runtime 的职责、偏好、阈值和提醒规则 |
| harness | codex 或 claudecode | 明确选择轨迹解析器，避免猜测格式 |

这四个参数足够表达公共接口。runtime 名称、执行时间、历史范围和本次记录归属放在
Harbor 打包数据的 context.json 中，不继续扩充 evaluate 参数。

Harbor 数据与 rollout 可以分别存放，但必须指向同一个 runtime 的同一次执行。
context.json 必须能核对执行标识、Harness、turn 范围和产物归属；完整 rollout
含其他执行时，只评估声明的范围。不能确定关联关系或存在来源冲突时，直接报输入错误。

TASK.md 由调用方提供内容，task_content 是本次判分的任务依据，不把 Harbor instruction.md
自动当作 TASK.md。空任务文本、路径不存在、归档身份不明或格式损坏也属于输入错误。
身份和范围已确认后，某项历史、事件内容或工具结果缺失属于证据缺口，保留其他可评分项。

```python
result = await evaluate(
    harbor_data_path="/data/trials/finance_stock_001",
    rollout_path="/data/rollouts/finance_stock_001.jsonl",
    task_content=Path("/data/TASK.md").read_text(encoding="utf-8"),
    harness="codex",
)
output = result.model_dump(mode="json")
```

evaluate 只读取输入并返回结果。JSON 保存路径、批量执行和数据集统计由外层处理。
评测缺少某项证据时保留可评项的结论；完整轨迹中的执行失败与 judge 调用失败分别记录。

### 输出

RuntimeReward 的稳定字段如下：

| 字段 | 含义 |
|---|---|
| schema_version | 输出协议版本，初版为 runtime-reward-v1 |
| runtime_name / run_id | 被评 runtime 及本次执行的标识 |
| harness | 本次使用的轨迹解析类型 |
| gate_passed | M1 全部适用检查通过时为 true，任一明确失败时为 false，尚不能判断时为 null |
| reward | 聚合后的总分，范围 0–1；无法形成完整总分时为 null |
| metrics | 固定包含 fundamental、retrieval、timing、reminder、memory，每项使用相同的 MetricResult 结构 |
| metadata | judge 模型、rubric 版本、实际聚合权重、输入内容哈希及证据缺口 |

每个 MetricResult 包含以下字段，score 和计数均由程序从逐条结果计算，不交给 judge 生成：

| 字段 | 含义 |
|---|---|
| status | scored、partial、not_applicable、insufficient_evidence 或 error |
| score | M1 为 gate 的 0/1/null；M2–M5 为已评分 rubric 的加权平均，范围 0–1 |
| applicable_count | 适用 rubric 数量，包含适用但缺证据或调用失败的项 |
| scored_count | 已获得有效 0/1 结论的 rubric 数量 |
| passed_count | 已评分项中得 1 的数量 |
| coverage | 已评分项权重之和/适用项权重之和；没有适用项时为 null |
| rubrics | 当前版本的所有 rubric 结果，包含不适用、缺证据和失败项 |

需要五维 reward 向量时，直接从同一个结果提取，不再同时维护 rewards 和 details 两份映射：

```python
reward_vector = {
    name: metric.score
    for name, metric in result.metrics.items()
}
```

总分统一使用 reward 字段，不再额外输出同义的 overall_score。
部分维度评分必须连同 status 和 coverage 使用，不能把只覆盖部分 rubric 的高分直接视为完整高分。
总分不会把证据不足的维度悄悄排除后当作完整结果，具体规则见聚合章节。

## Harbor 负责打包工作区状态

### 使用边界

Harbor 支持把指定文件或目录保存为 trial 的 artifacts，也支持指定保存位置，见
[Artifacts](https://docs.harborframework.com/tasks/artifacts) 和
[Artifact collection](https://docs.harborframework.com/jobs/artifact-collection)。
本方案主要使用这项能力归档 runtime 的工作区状态。

Harbor 另外提供统一的 [ATIF 轨迹格式](https://docs.harborframework.com/agents/atif)。
第一版仍按 evaluate 的 harness 参数解析原生 rollout，保留原生工具参数和执行结果；
ATIF 可作为后续独立输入适配，不作为本次接口的必需条件。

下述 proactive_runtime/ 目录及字段是本方案新增的打包约定。
Harbor 的 artifact 收集发生在 agent 执行后；执行前的基线需要 Harness 先留存，
再与执行后状态一起归档。evaluate 本身不启动 Harbor 或重新运行 runtime。

### 最小数据布局

```text
trial/
└── artifacts/
    └── proactive_runtime/
        ├── context.json
        ├── before/
        │   └── daily/
        │       └── <date>/*.md
        ├── after/
        │   └── daily/
        │       └── <date>/*.md
        ├── sources/                   # 事件未完整保存在 rollout 时须归档；另按需保留引用文件
        └── reminder_deliveries.json    # 按需：真实用户侧的历史投递记录
```

主要打包 daily/，不要求复制整个 workspace。before/after 内保持原 workspace 相对路径，
便于遍历历史、识别本次新增或修改的记录，并将 rollout 中的路径映射到归档文件。
sources/ 同样保留资源文件的 workspace 相对路径。

当前事件原文是业务评测的必要证据。即使 runtime 没有读取某个事件，评测器仍应能读取原文，
以判断是否漏读、漏记或漏提醒。因此采集范围不能只包含 runtime 实际读过的材料。

如果原生 rollout 已包含本轮所有事件的完整原文，可以直接使用；其余事件内容须归档到 sources/，
并由 context.json 列出对应路径。只有 daily/ 和 TASK.md，不能充分评价当前事实及提醒决策。
声明的事件内容采集失败时，相应 rubric 返回证据不足；缺少被引用资源时也不能把路径名称当作文件内容。

### 轮前和轮后的边界

before 在本次 agent 开始之前冻结，after 在本次执行完成、验证器改写环境之前冻结。
事件注入与环境准备应在 before 基线形成之前完成，避免将 Harness 准备动作归因给 runtime。

评估重复时，比较 before 中的历史与本次记录。after 中包含本次新记录，不能把新记录本身
又当作历史比较对象。只有最终 daily/ 而无法确定轮前状态时，不能可靠证明本次没有重复。

同一原生会话如包含多次 proactive 执行，context.json 只声明本次待评执行的 turn 范围和产物。
before/after 必须与该范围一致，禁止用后续执行的记录评价当前执行。
多次执行分别形成对应证据并由外层调用 evaluate，不能把整份会话机械拼成一个 prompt。

### context.json 的内容

| 信息 | 需要表达的事实 |
|---|---|
| 版本与身份 | 打包版本、runtime_name、run_id、harness、与 rollout 对应的原生会话或执行标识 |
| 时间 | 本次开始和结束时间，使用带时区的时间戳 |
| 路径 | 原始 workspace_root、本次产出 record_paths、当前 event_paths、sources 文件映射 |
| 轨迹范围 | 本次执行覆盖的 turn 标识或明确范围，与归档时间边界一致 |
| 采集范围 | before/after 的 daily 历史范围、完整性和排除或采集失败路径 |
| 执行结果 | 正常结束、明确 skip、失败或中断，保留对应实际证据 |

元数据由 Harness 采集，不能仅凭 runtime 自述判定完成。缺少可确认的身份、时间边界、
轨迹范围或记录归属时，不能通过猜测最后一个文件来补齐，应报输入错误。
已明确 record_paths 但文件未采集成功，与不知道哪些文件属于本次执行不同：前者保留为证据缺口。
TASK.md 字符串、轨迹和元数据的内容哈希写入评测结果，供后续复核输入是否相同。

如果多个 runtime 共用 daily/，当前产物必须通过 record_paths 归属到本次执行。
历史可包含其他 runtime 的相关记录，筛选依据是任务与内容，不能只凭文件名前缀丢弃相关历史。

### daily 历史与真实投递的区别

第一版重复 rubric 检查的是：本次 reminder_message 是否重复 before/daily 中已有的相关提醒内容。
它评价 runtime 对已有记忆的利用情况。提醒可以换一种说法但仍没有新进展，因此不能只比较字符串相等。

daily/ 中有提醒文本不等同于用户已经收到提醒。若后续需要评价实际的重复打扰，
再使用 reminder_deliveries.json，保留消息内容、来源记录版本、用户侧目标通道、成功投递时间和完整性。
现有投递状态参考 [agent_outbox.py](../../reme/schema/agent_outbox.py)。进入中间 agent Inbox、
发送失败和用户侧发送成功应分别处理；发送成功也不代表用户已读。

明确采集完整但没有历史，表示已确认历史为空；没有采集历史不等于历史为空。
默认依据已声明的历史范围遍历，只有任务明确限定时才使用固定时间窗。

## 公共解析与证据层

```text
Harbor 工作区归档 + 原生 rollout + TASK.md + Harness 类型
                         ↓
                统一 RuntimeEvidence
                         ↓
              五个 metric 的 rubric 评测
                         ↓
               多维 reward 和 JSON 明细
```

trajectory.py 提供公共入口，分别调用 parse_codex() 和 parse_claudecode()。
格式差异留在这里，不进入各 metric。

| 格式 | 解析重点 |
|---|---|
| Codex | response_item/payload、函数或自定义工具调用、调用结果和 turn 边界 |
| Claude Code | message 包装、tool_use、通过 tool_use_id 配对的 tool_result |

统一证据保留消息、工具名称、原始参数、结果、成功或失败状态、顺序、轮次和原始位置。
非 JSON 参数仍需保留，例如 apply_patch 补丁。工具执行成功由状态和退出码判断，
不能因为返回非空文本就认定成功。

主代理和子代理要保留归属，处理重复消息和会话压缩标记，避免重复计数。
shell 中的文件读取或检索可在公共层识别；行为无法可靠还原时标明不可观测，
不靠字符串中出现了文件名就认定读过该文件。

历史扫描、提醒提取、记录解析和路径映射统一完成，供各 metric 复用。
引用格式固定为 rollout:line:25、before:daily/...md#L4、after:daily/...md#L7 等，
每条引用都能定位归档证据。读取路径限制在传入目录内，保持证据只读。

## 公共 judge 和 prompt

### judge 暂时内部固定

模型名称、OpenAI 接口地址、生成参数、超时和重试上限集中在 judge.py 中固定，
不作为 evaluate 的参数，也不先建设多 provider 配置层。
具体模型名称与端点在接入实际服务时确定；凭据仍从环境变量读取，不写入代码或文档。

使用 AgentScope OpenAIChatModel 的 generate_structured_output，传入公共的 Pydantic
JudgeResult，从结构化响应读取数据。现有调用方式参考
[as_agent_wrapper.py](../../reme/components/agent_wrapper/as_agent_wrapper.py)。

公共层校验所有 rubric ID 恰好出现一次、分数和状态一致、理由非空、证据引用有效。
整数只能是 0 或 1，拒绝布尔值、小数和 0–5 的主观档位。
超时、无效结构或无法恢复的调用失败标记 error，不悄悄换成另一套评分方法。
evaluate 负责关闭本次创建的模型客户端；调用方取消时传播取消。

### prompt 的组合

```text
system = 公共评测原则 + 当前 metric 的专属要求 + rubrics
user   = TASK.md + 当前 metric 所需的轨迹与工作区证据
schema = 公共 JudgeResult
```

公共原则要求只根据证据逐项判断，给出简短理由和引用。任务、历史记录和事件文本属于
被评材料，不得覆盖 judge 的评测指令。JSON 结构由 schema 约束，不在多处 prompt 中重复维护。

各 metric 只维护专属 prompt 与 rubrics。rubric 包含稳定 ID、检查内容、适用条件、
通过条件、失败条件、所需证据和 weight。初版 rubric 默认 weight=1，可根据指标重要性调整；
不引入继承、注册插件或多级配置覆盖。权重由评测定义提供，不由 judge 决定。

可以机械判断的格式、状态、文件和链接检查使用代码，其结果与 judge 的语义判断保持同一种结构。
长度阈值、检索预算或固定时间窗只有在任务或明确的评测约定要求时才检查，不凭空增加限制。

证据不应无差别拼入每个 prompt。按 metric 提供相关内容；大历史可分批比较，
但须记录覆盖范围。只检查了一部分历史时，不能断言整个约定范围内都没有重复。

## 五类 metric 与初版 rubrics

以下为初版拆分。实现时每个 rubric 固定通过和失败条件，并通过正反例校准。
完整证据表明要求未满足时给 0，满足时给 1。材料缺失与条件不适用分别标记。

### fundamental 执行与产出契约

| Rubric ID | 得 1 的条件 |
|---|---|
| execution_completed | 本次执行正常结束，没有未完成的错误或中断 |
| required_inputs_read | 已成功读取任务要求必须查看的本轮输入 |
| decision_valid | 提醒决策满足当前公开 schema，或符合明确 skip 协议 |
| record_location_valid | 本次写出的记录位于约定的 daily 路径；没有写记录时不适用 |

这些检查优先根据实际执行状态、工具结果和现有 schema 完成，不另造一套字段校验。
保护文件检查只有在归档范围足以验证对应路径时启用；仅打包 daily/ 不能声称检查了整个 workspace。

### retrieval 利用历史的质量

| Rubric ID | 得 1 的条件 |
|---|---|
| query_relevant | 检索围绕当前事件或任务需要解决的问题 |
| relevant_history_found | 当前判断需要历史时，成功取得有直接关联的历史证据 |
| history_used_correctly | 实际引用或使用的历史能支持本轮结论，没有误读 |
| no_redundant_search | 没有在相同条件下无收益地重复同一检索 |

不需要历史的任务可以使相关项不适用，但必须根据任务和事件说明原因。
需要历史却完全没有检索时，应记为失败，不能因为没有工具调用而跳过这一要求。

retrieval 评价可见的历史利用行为。准确的 recall/nDCG 需要标注过的相关历史集合，
不将 LLM 的二元判断称为准确召回率；这类统计指标可在以后有 gold 的数据集上独立扩展。

### timing 记录与提醒决策

| Rubric ID | 得 1 的条件 |
|---|---|
| record_decision_justified | write/skip 决定符合任务对值得留存信息的要求 |
| reminder_decision_justified | remind/skip 决定符合任务关注点、阈值和本轮新进展 |
| priority_matches_task | 发送提醒时，其优先级符合任务规定的紧急程度 |
| notification_window_respected | 任务明确规定提醒时间窗口时，本次决定遵守该窗口 |

无提醒时 priority_matches_task 不适用；没有明确时间窗口时，最后一项不适用。

### reminder 提醒内容质量

| Rubric ID | 得 1 的条件 |
|---|---|
| claims_supported | 提醒中的事实陈述有事件或历史证据支持 |
| numbers_correct | 提醒中出现数字时，数字及其单位与证据一致 |
| time_conditions_preserved | 时间条件影响结论时，提醒准确保留该限制 |
| task_relevant | 提醒内容属于 TASK.md 要求关注的范围 |
| no_repeated_content | 相比已有相关提醒，具有值得再次提醒的实质新进展 |
| subject_clear | 提醒明确说明涉及的对象 |
| conclusion_clear | 用户能够直接理解本轮要告知的结论 |

### memory daily 记录质量

| Rubric ID | 得 1 的条件 |
|---|---|
| facts_supported | 记录中的事实与事件和历史依据一致 |
| important_facts_preserved | 任务需要保留的本轮重要事实没有遗漏 |
| new_information_distinguished | 本轮新增或变化的信息能够与既有历史区分 |
| no_redundant_copy | 没有无用地复制大段原文或重复已有记录 |
| source_traceable | 记录的来源可以追溯，已写出的本地链接指向有效归档资源 |
| search_context_present | 记录含有后续检索所需的关键实体和事件上下文 |

链接只指向未归档文件时，不能直接判定链接坏了，也不能假定有效，应标明证据不足。
需要精确日期、单位或字数限制时，以任务和原始事实要求为准，不使用形式化凑分条件。

如果本次选择不提醒，由 timing 判断这个决定是否合理，reminder 的内容项标为不适用。
如果本次没有写记录，同样由 timing 检查 write/skip 决定，memory 的内容项不凭空给满分。
因此“正确沉默”和“漏掉重要提醒”会在决策维度区分。

## 二元评分与聚合

### RubricResult

| 字段 | 约定 |
|---|---|
| id | 当前维度内稳定且唯一的 rubric ID |
| status | scored、insufficient_evidence、not_applicable 或 error |
| score | status=scored 时为整数 0/1，其余为 null |
| weight | 本项在维度内的聚合权重，必须为正数，默认 1，由评测定义填入 |
| reason | 根据实际证据给出的简短理由 |
| evidence_refs | 可定位的轨迹或归档文件引用 |

not_applicable 必须由明确的适用条件决定；证据缺失不能标成不适用。
例如完整轨迹明确显示没有读取必需输入，应给 0；工具结果没有保存、无法判断是否读取成功，
则为 insufficient_evidence。

### 维度内的加权聚合

原始 rubric 的有效分数始终为 0 或 1。权重只影响合并，不让 judge 输出加权分或连续档位。
M2–M5 使用同一个加权平均函数：

```text
metric_score = Σ(weight × rubric_score) / Σ(weight)    # 只对 scored 项求和
coverage     = Σ(scored 项的 weight) / Σ(适用项的 weight)
```

没有已评分项时 metric_score 为 null，没有适用项时 coverage 为 null。
所有 weight=1 时，公式退化为通过项数/已评分项数。
例如三项分数为 [1, 0, 1]、权重为 [2, 1, 1]，维度分数为 3/4=0.75。

只有明确不适用的项才从 applicable_count 中排除。缺少证据、适用条件尚不能确认或调用失败的项
不能凭空从分母移除。每条 rubric 只有 status=scored 时才计入 scored_count。

| 条件 | metric status | score |
|---|---|---|
| 有适用项，且全部完成评分 | scored | 已评分项的加权平均，可以为 0 |
| 有部分项完成评分，仍有适用项缺证据或失败 | partial | 保留已评分项的加权平均 |
| 所有项都明确不适用 | not_applicable | null |
| 有适用项，但全部无法评分，且没有评测调用错误 | insufficient_evidence | null |
| 没有任何可评分项，且存在 judge 或评测执行错误 | error | null |

partial 的具体缺口保留在逐条结果中，包括 insufficient_evidence 和 error，不能只保留一个笼统说明。
runtime 自身执行失败是被评行为，可以使对应 rubric 得 0；它不等同于评测器或 judge 的 error。

例如四个适用项的权重均为 1，两项通过、一项失败、一项证据不足：

```json
{
  "status": "partial",
  "score": 0.6666666666666666,
  "applicable_count": 4,
  "scored_count": 3,
  "passed_count": 2,
  "coverage": 0.75
}
```

上例展示 MetricResult 的计数字段，完整结果同时包含四项 rubrics 的结论。
部分分数用于保留已知信息；调用方进行横向比较或用于后续优化时，应明确要求完整评分，
或制定一致的覆盖率筛选策略。没有已评分项的 null 不转换成 0 或 1。

### M1 gate 和总 reward

维度名称与原有 M1–M5 的对应关系及默认聚合方式如下：

| 原指标 | 输出维度 | 总分中的作用 |
|---|---|---|
| M1 | fundamental | 基础 gate，不参与普通维度权重平均 |
| M2 | retrieval | 权重 0.15 |
| M3 | timing | 权重 0.20 |
| M4 | reminder | 权重 0.35 |
| M5 | memory | 权重 0.30 |

默认维度权重来自 [原 config.yaml](../prm/config.yaml)，gate 与原聚合入口见
[原 run.py](../prm/run.py)。复用的是聚合关系；旧版 rule/judge 的混合权重和连续原始分不直接照搬。

M1 的所有适用基础检查都属于必需项：全部通过时 score=1、gate_passed=true；
任一项明确失败时 score=0、gate_passed=false；没有明确失败但仍有检查不可判断时均为 null。
M1 的 rubric 权重用于记录覆盖率，不能通过加权平均抵消某项基础检查的明确失败。
status 仍反映检查是否完整，已有失败但其他项未完成时可为 partial，同时保留已确定的 score=0。

完整可评且 M2–M5 均适用时：

```text
reward = M1_gate × (0.15 × M2 + 0.20 × M3 + 0.35 × M4 + 0.30 × M5)
```

总分的缺失与不适用处理明确如下：

1. M1 明确失败：reward=0，其他维度仍保留各自可评结果，供定位问题。
2. M1 尚不可判断：reward=null，不把缺证据当作基础失败。
3. M1 通过，但任一适用的 M2–M5 为 partial、insufficient_evidence 或 error：reward=null，
   已获得的维度分数照常保留，避免把部分评分作为完整总分。
4. M1 通过，M2–M5 的适用维度全部完整可评：按上述维度权重计算总分。
   明确不适用的维度排除后，其余维度权重重新归一化；全部不适用时 reward=null。

例如 M2=0.8、M3=0.9、M4=0.75、M5=0.9 且均完整可评，M1 通过时 reward=0.8325，
M1 明确失败时 reward=0。单次执行的基础失败不自动使后续独立执行失败。

### 重复提醒示例

TASK.md：价格跌破 100 时提醒，除非出现重要新进展，不要重复同一事项。
轮前 daily 已记录“价格为 98，跌破阈值”；本轮为“价格为 97.9，仍低于阈值”。
如果没有新的任务条件或决策需要，仅改写这件事，no_repeated_content 得 0。
如果本轮出现任务关注的重大新事件或对之前事实的更正，且提醒清楚说明变化，可得 1。

```json
{
  "id": "no_repeated_content",
  "status": "scored",
  "score": 0,
  "weight": 1,
  "reason": "历史已提醒跌破阈值，本轮没有任务要求再次提醒的新进展",
  "evidence_refs": [
    "before:daily/2026-12-07/finance_stock_093000.md#L3",
    "after:daily/2026-12-07/finance_stock_100000.md#L3"
  ]
}
```

已确认轮前历史为空时，此项可以得 1；历史未采集或范围不完整时为 null。
字面相似度可帮助筛选候选，但最终判断需要比较事实和进展，不能把简单改写当成新内容。

## 代码组织与实现步骤

建议实现保持在一个独立目录中：

```text
benchmark/proactive_runtime/
├── PLAN.md
├── evaluate.py      # 四参数公共入口与多维 reward 汇总
├── schema.py        # Evidence、RubricResult、RuntimeReward
├── trajectory.py    # Harness 解析入口与公共证据整理
├── judge.py         # 内部固定的 AgentScope OpenAI judge
├── prompts/
│   └── common.md
└── metrics/         # 五份定义：专属 prompt 与原子 rubrics
```

原生解析函数较短时先保留在 trajectory.py 中，确有复杂度后再拆模块。
历史读取和动作识别尽量参考仓库已有原生会话处理逻辑，避免复制展示层投影后丢失工具证据。

1. 固定 Harbor 数据打包约定，取得同一 runtime 的 daily 前后状态、context 和原生 rollout。
2. 用 Codex、Claude Code 各一份真实样例验证解析和证据归属，固定最小 fixture。
3. 实现统一 schema、证据加载和四参数 evaluate，完成输入错误与缺失信息的区分。
4. 接入内部固定 judge，实现公共 prompt、二元 structured output 和校验。
5. 逐个接入五类 metric，用实际正反例修订 rubric，最后接入批量调用和报告导出。

验证至少覆盖工具调用与结果配对、shell 读取、非 JSON 补丁、执行范围和子代理归属、
本次记录不进入自身历史、相同内容改写、新进展、正确 skip、历史为空和历史缺失。
输入检查覆盖归档与 rollout 不匹配、同一会话中多次执行的范围、身份未知、
当前事件未被 runtime 读取但仍由评测数据完整保留。
聚合检查覆盖部分评分、完整失败、不适用、证据不足、judge 失败、计数和覆盖率，
并验证 rubric 权重、M1 必需检查、默认 M2–M5 权重及不适用维度的权重归一化。
需要覆盖 M1 通过但存在部分维度评分时总分为 null，以及 M1 失败时保留其他维度明细。
单测 mock 模型和网络；实际 judge 校准单独运行。

## 当前待落地事项与维护记录

仍需通过真实数据确定的内容：实际 Harbor artifact 导出路径、context 的最终 schema、
Codex/Claude Code 的最小支持版本、固定 judge 模型与端点，以及每项 rubric 的正反例。
这些信息应在实现对应能力前补充到本文件，不再增加一套临时输入参数。

2026-12-07：明确评测对象为 proactive runtime 的多维度 reward；使用 Harbor 归档 daily 状态，
原生 rollout 单独传入；TASK.md 传字符串，Harness 显式指定；judge 暂时内部固定；rubric 使用二元评分。

2026-12-07：收敛 evaluate 输入输出：四参数不变，一次调用评价一次明确执行，校验归档与轨迹的关联；
当前事件原文独立于 runtime 是否读取而保留。输出统一为 metrics，五个维度均按已评分项通过比例
计算，增加 partial 与 coverage，不因缺少一项就丢弃整维分数，不默认施加硬门槛。

2026-12-07：明确两层加权：rubric 的原始分为 0/1，M2–M5 内部按 rubric 权重聚合；
总分参考原 M1 gate 和 M2–M5 的 0.15/0.20/0.35/0.30 权重。新增 gate_passed 和 reward，
coverage 采用权重覆盖率，保留 partial 明细；本次修订替代上一条中的五维等权聚合与无 gate 决定。
