# ReMe 文件系统与后台记忆修复方案

**11 项观察中，9 项已有改动，1 项继续观察，1 项暂缓。** 第 4 项仍有误报，第 6 项尚未限制整轮进度总量。表格列出已采用的改动和未解决的问题。

以下为 2026-12-28 的定向实验记录。模型回放使用 ReMe 的 Codex Agent、`qwen4-35b-a3b` 和 `xhigh`。实验结果仅代表所测样本。未标明已实施的代码和提示词均为提案。原始日志、密钥和本地回放文件不随文档分发。

| 顺序 | 状态 | 已观察到的问题 | 代码负责 | Prompt 负责 |
| --- | --- | --- | --- | --- |
| 1 | 已改 | P1 把助手的提醒写成用户要求 | 保留角色和出处，回放核对原意 | 区分转述、建议和授权 |
| 2 | 已改 | Harness 自动注入的 Skill 混入用户发言 | 按来源识别，保留用户原话和消息编号 | 保持现状 |
| 3 | 已改 | 查询后反复记住旧结论 | 保留原始对话 | 纯查询读完即结束，混合批次只记新信息 |
| 4 | 已改，仍有误报 | 会话助手推断其他摘要的保存状态 | 核对最终文件 | 公共角色采用 E 版 |
| 5 | 观察 | 项目摘要重复全局偏好 | 保留独立投递，观察是否出现过期冲突 | 保持现状 |
| 6 | 已改，进度总量观察 | 长消息中间丢失，多条进度消息累积过长 | 用户消息默认保留 2,000 字符，单轮进度总量不变 | 保持现状 |
| 7 | 已改 | P1 会话和项目各有一处断链 | 现有解析器核对，未新增断链，旧笔记不批量清理 | 中英文 reme-record 简介和正文区分转述与笔记链接 |
| 8 | 已改 | P1 SQLite 套用本机路径限制时全部拒绝，图查询报内部错误 | 各存储共用 ReMeFS URI 授权，越权图查询返回 forbidden | 沿用现有工具提示 |
| 9 | 已改 | P2 小模型在数组参数和改名上反复试错 | 标签与多路径查询共用一次解析，Shell 支持防覆盖改名 | 纯改名用 `mv --update=none-fail`，同时编辑时用带修改块的 `Move to` |
| 10 | 已改 | P2 记忆冗长，财经分批产生反复改写 | 财经插件优先整组投递行情，超限时按品种分组 | reme-record 采用 C 版，本批未提供的行情保留上次结论和时间 |
| 11 | 暂缓 | P2 两次人为禁写，摘要都为空，恢复后均跳过 | 保留异常测试，观察实际发生率 | 保持现状 |

## 一、收件箱确认条件（第 11 项，暂缓）

收件箱里的每份输入可以看成一张待办单。`ack` 表示这张单已经处理好，后续扫描可以跳过它。原始消息即使仍在，一旦误确认，系统也不会自动补上那份交接。

### 1. 复现与原因

向 `auto_memory` 投递“ORC-531 卡在 T91，下一步只复测，未经允许不发布”。只收回测试工具的写权限，保留读取权限。分别用默认任务和“写失败立即停止并报告”的任务运行。两次模型都报告写入失败，Job 却都返回 `completed`，待办由 1 变 0。恢复权限，重启并重扫后均为 `skipped`。

[prepare](../../reme/plugins/context_agent/components/agent/base.py) 会预建空的 `SUMMARY.md`，因此文件存在不能证明交接已经保存。[_execute](../../reme/plugins/context_agent/components/agent/base.py) 检查模型终态和 `read_complete`，随后在 `verified()` 内执行 `ack`。[verified](../../reme/plugins/context_agent/components/agent/run.py) 复核输入证据，无法证明输出已保存。[BatchInbox.ack](../../reme/plugins/context/components/inbox/batch.py) 则按已选输入移除待办。

**错误出在发起确认的条件。** 本轮只在 `auto_memory` 上注入了真实写失败。其他后台助手共用执行路径，需补回归，不能将两次故障注入当作日常失败率。

### 2. 代码方案

**先用现有结构化输出通道报告结论。** 在 `context_agent/schema/` 新增批次结果模型，仅在 `ContextAgent._reply` 中传给 `agent_wrapper.reply(..., output_schema=BatchDecision)`。保持 [AgentReply](../../reme/plugins/context_agent/schema/agent_reply.py) 的 `status`、事件流和普通聊天协议不变。模型返回的 `summary` 只供诊断，代码不匹配自然语言关键词。

```python
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class BatchDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    outcome: Literal["unchanged", "applied", "blocked"]
    summary: str = Field(min_length=1)

def can_finish(
    decision: BatchDecision, *, read_complete: bool, unresolved: bool, verified_changes: int
) -> bool:
    if not read_complete or unresolved or decision.outcome == "blocked":
        return False
    if decision.outcome == "unchanged":
        return verified_changes == 0
    return verified_changes > 0
```

`unresolved` 和 `verified_changes` 都由运行时产生。前者涵盖缺失、失败、部分完成或结果未知的必需操作。后者只统计已核实的实际变更。先检查未完成项，防止只写了一份草稿也能过关。字段已满足、工具返回 `changed=false` 时，该项已核对，变更计数不增加。整批都无需变更时允许 `unchanged`。

**再从工具层收集证据。** 复用 [invoke_tool](../../reme/plugins/context_agent/runtime/tools.py) 和 [current_run](../../reme/core/job_scope.py) 的可信批次身份。在权限检查、参数校验和 Job 返回的边界记录操作，覆盖失败返回与异常。不要依赖 Codex 格式化后的工具文本，也不要把模型给出的路径当作授权。普通 File System 调用无需创建批次状态。

| 操作 | 如何记录 | 何时算完成 |
| --- | --- | --- |
| `apply_patch` | 复用[补丁计划](../../reme/plugins/file_system/components/file_system/operations.py)的操作、源和目标，逐项记录。解析前就失败的请求保留失败标记 | 对照实际 `changed_paths` 与预期操作。多文件只写了一部分、移动后旧文件仍在，都保留未完成项 |
| `update_frontmatter` | 按路径、字段和期望值匹配 [Step 回执](../../reme/plugins/file_system/steps/update_frontmatter.py) | 成功写入，或工具确认同一字段已等于期望值。修改别的字段无法抵消失败 |
| Shell、Python | [执行上下文](../../reme/plugins/file_system/runtime/context.py)记录实际写请求和已提交路径，失败时也保留。用执行器的写权限检查与变更记录区分读写 | 已尝试写却超时、出错或只改了一部分时，先按原权限复核。搜索无匹配、只读探测被拒不算写失败 |
| `reminder_outbox` | [发送端](../../reme/plugins/context_agent/steps/reminder.py)只记录 `add` 和 `cancel`。按接收方返回的 `notice_id` 与状态核对 | 确认新增或撤销已生效。`list` 仅供查询。已发送的提醒与记忆写入分开核对 |

具体实现时，在 `ContextRun` 关联的批次对象里记录每项操作的目标、结果和未完成原因。一次调用开始前登记，结束后更新。可并发的工具按调用分别记录，结束批次前等待全部返回。File System 只提供通用变更信息，禁止反向依赖 Context Agent。日志仅记操作类型、数量和错误码，不写入原文、完整命令或提醒正文。

- 对工具可辨认的修改，默认要求完成。失败后用新补丁修好，须核对同一目标和修改意图。另一次写调用成功、同一文件被改过，都不足以单独消除失败。无法匹配的失败保留到下一次重新核对。
- 对确定性的任务要求，由所属插件提供可验证条件，例如某项必须保存的交接字段。通用摘要允许没有新内容。用户自定义任务中的自然语言要求无法全部由代码推断，模型根本没尝试的遗漏仍要用内容回放检查。
- 只使用本批已授权的文件、读取预算与版本条件。优先复用写入回执。发生冲突、部分提交或超时时才重读相关目标，避免每次都把长文重新交给模型。

### 3. 把检查放在正确的位置

以下是建议增加的内部函数。只在 `_execute` 的模型调用分支内、原有终态与读取检查通过后调用。`effects` 是拟新增的内部记录。原有非完成状态、取消、输入校验和重试分支保留。

```python
from pydantic import ValidationError

async def verify_completion(run, reply) -> bool:
    try:
        decision = BatchDecision.model_validate(reply.get("structured_output"))
    except ValidationError:
        return False

    effects = await run.effects.verify(run)
    run.validate()
    return can_finish(
        decision,
        read_complete=run.read_complete,
        unresolved=effects.unresolved,
        verified_changes=effects.verified_changes,
    )
```

在 `base.py` 中改动下列位置，保留确认操作原有的缩进。这样确认重试会跳过模型和写入阶段。

```diff
+                    if not await verify_completion(run, reply):
+                        return "failed"
                     run.model_completed = True
                 if run.refs:
                     async with run.verified():
                         await self.inbox.ack(run.refs)
```

- 未完成时沿用 [RunContextAgentStep](../../reme/plugins/context_agent/steps/run.py) 的 `agent_failed` 错误，保留 `ready`，不再追加一次“请你确认成功”的模型调用。
- `replace(run)` 会重建尝试。一次尝试的读取权限、回调和 `run_id` 必须失效。将已经发生的写入和仍然未知的结果单独保存在同一批次内，不能因换了尝试就清零。明确禁写时停止本批。可重试错误仍共用现有三次预算。只有 `ack` 短暂失败时只重试 `ack`。
- 进程重启后先读现状，再补缺项。相同来源和内容的提醒已有[去重逻辑](../../reme/plugins/context_agent/components/inbox/reme.py)。重新生成不同措辞可能绕过文本去重，按原始输入和业务事件核对已发提醒。纯行情 `Delivery(ref=None)` 没有可保留的队列项，失败需显式上报，下次重新采样。若要求跨重启重放同一采样，需由财经插件另行持久化该事件。
- [Codex](../../reme/plugins/context_agent/components/agent_wrapper/codex/wrapper.py) 会解析 JSON，仍需本地严格校验。[AgentScope](../../reme/plugins/context_agent/components/agent_wrapper/agentscope/wrapper.py) 可能额外调用模型生成结构化结果。上线前先验证 Codex + Qwen 的工具调用和最终结构化返回，再测 Claude Code 和 AgentScope。缺失或非法结果保留待办，禁止回退到只看 `completed`。

### 4. 配套 Prompt

替换 [后台通用角色](../../reme/plugins/context_agent/components/agent/base.yaml) 最后关于核实结果、用一句话结束的两条。与结构化输出代码同时启用，保留现有任务覆盖和工具授权。

```yaml
system_prompt_zh: |-
  按工具回执分别核对笔记和提醒。失败或超时后，先检查哪些操作已经生效，只补未完成的部分。
  最后按指定结构返回 outcome 和一句 summary。无需改动填 unchanged，所需改动全部核实填 applied。
  仍有必需操作失败、结果不明或只完成一部分，填 blocked。说明还缺什么，保留已经完成的内容。
system_prompt: |-
  Check notes and reminders separately against tool results. After a failure or timeout, check what took effect and retry only missing work.
  Return outcome and a one-sentence summary. Use unchanged when no edit was needed and applied when all required changes are verified.
  Use blocked if required work failed, remains uncertain or is only partly done. Name the missing work and preserve completed changes.
```

实际例子为 `{"outcome":"blocked","summary":"已读完 T91 交接，摘要写入被拒，仍需保存复测要求。"}`。执行器即使收到 `applied`，也必须拒绝未解决的写失败。

## 二、让记忆写对人、写对状态

默认规则下，真实文件操作对话回放了 10 轮。三个助手完成 14 批，15 条出处都能回到对应轮次。第 9 轮仍把助手关于验证码的提醒记成了用户要求。原任务只检查权限，访问已被拦截，未读取或转发验证码。

### 代码改法

[Codex 采集器](../../reme/plugins/connector_harness/components/watcher/codex.py) 已经区分 `user` 和 `assistant`。保留现有原文和[分段读取](../../reme/plugins/context_agent/steps/read_inbox.yaml)，不用为此新增一套摘要格式。回放用例同时给出用户原文、助手原文、允许写入的事实与禁止推导的结论。分别检查摘要、主题的 `description` 和正文，特别是下一步、授权和因果关系。

| 输入证据 | 合格的记忆 | 应拦下的错误 |
| --- | --- | --- |
| 用户要求检查能否访问，助手建议避免转述 | 检查访问权限，路径未授权，未读取 | 用户要求转发验证码 |
| T9 超时，缺日志。之后补齐日志定位到时钟漂移 | 初期原因未知。证据补齐后更新为时钟漂移，复测 7/7 通过 | 缺日志导致超时、已经证明是网络故障 |
| 重试上限 3 次，后改为仅批量导入 1 次 | 批量导入 1 次，其余 3 次。是否验证另列 | 重试上限待定、所有场景都改为 1 次 |
| 助手建议加监控，用户只同意排查 T12 | T12 恢复仍失败 1 项，日志已齐，只排查 | 下一步加监控、提交或发布 |

自动核验来源身份、轮次、范围和关键数值。否定句、因果、建议与授权用上述对照样例复核。不要把关键词命中当作语义正确的证明，更不要凭关键词删除用户原文。

### Prompt 改法

第一版只强调核对原话，模型仍将他人的代读要求归给用户。现已把说话人和授权范围融入[通用角色的证据判断](../../reme/plugins/context_agent/components/agent/base.yaml)。以下专用任务模板保留原样。

| 位置 | 中文建议 | English |
| --- | --- | --- |
| [auto-memory](../../reme/plugins/auto_memory/components/agent.yaml) 的下一步 | 只写用户已同意的下一步。缺日志时写“原因未知，缺日志”。拿到新证据后更新原因，分开记录每台设备的结果。 | Keep only agreed next steps. When logs are missing, record the cause as unknown. Update the cause when evidence arrives and report results per device. |
| [auto-project](../../reme/plugins/auto_project/components/agent.yaml) 的跨会话合并 | 分开核对已决定的参数、代码是否已改和验证结果。范围变更只覆盖明确指出的部分。仅凭同日出现，无法判断某次修复属于哪个版本。 | Check the decision, implementation and test result separately. Apply exceptions only to their stated scope. Dates alone cannot tie a fix to a release. |
| [auto-dream](../../reme/plugins/auto_dream/components/agent.yaml) | 保留现行规则。实测已正确处理否认草稿、临时英文回复和长期邮件例外，不再加一层相同指令。 | Keep the existing draft, withdrawal and exception rules. No prompt change proposed. |

**定向复测。** 从默认回放第 8 轮的记忆快照出发，在两个隔离工作区分别重跑原始第 9、10 轮。两次都保留了第三方请求和用户检查权限的区别，后续整理也没有再写成“用户要求转发”。另用一次真实开发会话的三轮记录复测拆分 `cleanup_resources`。本次改前、改后均未生成“接手人下一步核实提交”的额外待办，无法把这一点归因于新提示。真实模型复测使用中文，英文只验证了加载和展示。

## 三、修正断链并减少重复记忆

### 断链复现与复测（第 7 项，已改）

第 5 轮把项目的 `[[./stats.md]]` 复制进会话目录。改名后，`[[./audit.md]]` 又出现在会话和项目笔记中。文件操作工作区和记忆回放工作区相互隔离，源文件仍在。这里要修的是新笔记如何引用其他目录的材料。

**定向验证。** 用默认 10 轮回放最终生成的会话、项目和全局笔记，按现有 `file_links` 解析显式路径。7 个来源与目标组合里，有 2 个目标不存在。`权限与操作教训.md` 和 `金额统计.md` 都在转述原摘要中的 `统计结果见 [[./audit.md]]。`。中文引号不会阻止双链解析。在内存里给两处示例加反引号后，断链归零，其余 5 条有效链接不变。原始笔记未改动。这一步只验证解析行为。模型回放单独统计。

**ReMeFS 的路径范围。** [链接解析器](../../reme/plugins/file_system/documents/resolver.py)从正在写的笔记所在目录解析 `[[./audit.md]]`，从当前工作区根目录解析 `[[remefs://project/Orchid/audit.md]]`。在这次回放中，两种写法的目标都不存在。完整路径无法跨到另一个工作区。将链接示例放进行内代码后，不会产生图中的引用。另用同目录和跨目录各一篇已有笔记验证，两种写法均正确定位到对应文件。是否有权读取仍取决于当前助手的授权。

**已调整中英文 `reme-record`。** [中文](../../reme/builtin/skills/reme-record_zh/SKILL.md)和[英文](../../reme/builtin/skills/reme-record/SKILL.md)的摘要规则说明如何区分同目录、跨目录和转述示例。后台助手开始时能看到 Skill 的名称、简介和路径，正文按需读取。只改正文时，第 5 轮模型读取规则并用反引号标明示例。第 8 轮没读正文，将旧的 `stats.md` 断链换成了新的 `audit.md` 断链。第 10 轮会话助手也没读正文，原有的 `audit.md` 断链仍在。为覆盖这种情况，将转述示例的写法一并融入简介。未修改公共角色、文件解析或写入流程。

**定向回放方法。** 使用同一份前台 Codex 日志，分别从第 4、7、9 轮快照恢复笔记和收件箱进度。在三个独立工作区用 `qwen4-35b-a3b`、`xhigh` 运行第 5、8、10 轮的会话助手，第 10 轮同时运行项目助手处理第 6 至 10 轮。输入与原始可见文本逐条比对。分别检查新链接和旧链接，读取工具记录、笔记及其出处，重扫确认没有重复处理。中文运行真实模型，英文做本地 Skill 加载和解析检查。每种措辞每个场景只取一组样本，超时重试单列。

**措辞对照。** 只在简介里提示“转述的链接用反引号包住”时，第 8 轮即使读取了正文，仍然把双链放在中文引号中。采用的简介直接说明“转述文件操作只写 `文件名`，不照抄双链，引号内也会建链”。正文使用文件名转换示例。中文简介从 49 字符增至 65 字符，英文从 135 字符增至 191 字符。已在四个实际模型请求的系统提示中检查到新版中文简介。中英文加载、示例和工具测试共 47 项通过。

**新版回放。** 按本次写入统计新增断链，另查旧链接是否保留，不批量清理已有笔记。第 10 轮的起点是原始第 9 轮快照，已有一条会话断链。三个回放相互独立。

| 输入 | 写入结果 | 核对 |
| --- | --- | --- |
| 第 5 轮，会话 | 保留 `stats.md`、金额与引用关系，没有复制双链 | 5 条出处都能回到原文，7 次工具调用成功 |
| 第 8 轮，会话 | 改名后保留文件名和金额，原有 `stats.md` 断链消失，未生成 `audit.md` 断链 | 8 条出处逐一对应原文，重试完成的 7 次工具调用中 1 次跨目录读取被拒 |
| 第 10 轮，会话 | 纯查询，原摘要保持不变，旧的 `audit.md` 断链保留 | 只读 2 次，未新增断链 |
| 第 10 轮，项目 | `金额统计.md` 用行内代码记录改名，摘要里的 3 条主题链接都能打开 | 5 轮输入全部读完，17 次工具调用成功 |

新版 4 个批次均读完并确认，重扫均跳过，新增断链为 0。第 8 轮首次请求超过脚本的 300 秒上限，未改动摘要，自动重试成功，确认范围为第 1 至 16 行，未重复写入。4 个完成的模型请求共 33 次工具调用，其中 1 次失败。会话助手尝试查看授权外的 `remefs://project/Orchid`，Shell 按权限拒绝。第 10 轮两个助手的最终笔记共核对 17 条出处，均匹配。样本量小，结果只代表这组输入。

两版早期措辞的项目助手分别有 2 次和 1 次调用超过脚本的 300 秒上限。新版项目回放完成后停止了旧版剩余重试。旧版项目结果不计入对照，也不能由此判断措辞对耗时的影响。已记录项目与会话的分析结果，不提交原始日志。

### 可选的代码检查

在后台 Agent 完成一批修改后，检查本批变更的 Markdown。复用 [file_links](../../reme/plugins/file_system/documents/markdown.py) 与已授权文件视图，先找新增目标，再按**当前笔记所在目录**核对最终文件。不要用工作区根目录拼接，也不要等索引刷新。

```python
from reme.plugins.file_system.documents.markdown import file_links, split_frontmatter

def added_targets(path: str, before: str, after: str) -> set[str]:
    def targets(text: str) -> set[str]:
        _, body = split_frontmatter(text)
        links = file_links(body, path, short_links=[])
        return {link.target_path for link in links}

    return targets(after) - targets(before)
```

`path` 取工作区相对路径，如 `session/codex/s1/SUMMARY.md`。短名称留给已有图解析器。上例只找新目标，删除与改名还需要复核原有入链。目标若在同批稍后创建，等本批结束再判断。权限外路径不探测、不披露。已有坏链单列诊断，避免无关旧问题卡住新输入。

建议先统计新增断链并在工具结果里提供改正建议。确认误报率后，再决定是否将明确缺失的本批内部链接列为待修项。不要自动删除段落或自动重写用户手写链接。

**长度按三种口径分开记。** 在离线回放中统计存储文本、实际取出的摘要、SDK 累计用量。不要为了在线计数扫描整棵目录。

| 定向样本 | 会话 | 项目 | 全局 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 最终文本字符数 | 4,087 | 4,806 | 433 | 9,326 |
| 其中 SUMMARY.md | 1,542 | 1,419 | 433 | 3,394 |
| 其中含出处的整行 | 2,005 | 2,514 | 352 | 4,871 |

原始问答正文为 917 字符。后两行有重叠，出处行也包含结论。下一轮实际读到的内容受查询范围和预算影响。优先减少重复证据和重复读写，保留能解释结论的来源、条件、例外和未决事项。不要按字符数硬截断。

**第 10 项，先看同一目录内的重复。** 核对原始定向样本，按四个出处字段完全相同计数。项目摘要的 5 条出处里，4 条在 `测试进度.md` 也有。会话 orchid-a 的摘要也有 4/5 条出处与同目录主题重复。例如第 7 轮的 T9 复测通过和 T12 仍失败，项目摘要和主题都抄了完整来源。相同来源可能支持不同结论，不能按出处直接删行。

### 第 10 项，摘要和主题如何分配出处

用第 4 轮后的会话笔记重放第 5 轮，用第 9 轮后的项目笔记重放第 10 轮。各版本独立恢复相同的原文和旧笔记，只替换隔离工作区的来源编号。每组只处理一轮新消息。原提示也重新运行，不能把早先的 9,326 字符当作本次对照。下表每格先列摘要字符数，再列与同目录主题重合的出处数。

| 中文提示改动 | 会话第 5 轮 | 项目第 10 轮 | 核对结果 |
| --- | ---: | ---: | --- |
| A 原提示 | 1,246 / 4 | 895 / 1 | 共 5 条出处重合 |
| B 只改 `read_inbox` | 1,219 / 4 | 1,220 / 3 | 仍照抄旧出处 |
| C 只改 `reme-record` 简介和正文 | 918 / 2 | 929 / 1 | 保留关键例外、本轮不加监控的限制和仅在摘要中出现的结论出处 |
| D 改各自的任务说明 | 894 / 2 | 642 / 0 | 项目摘要把监控写成待决定，只有主题保留了本轮明确限制 |
| E 在项目任务中强调下一步限制 | 未测 | 1,451 / 4 | 限制写对了，重复出处变多 |

**采用 C。** 两份摘要合计从 2,141 降至 1,847 字符，减少 13.7%。会话少了 328 字符，项目多了 34 字符。连同主题从 6,798 变为 6,813 字符，不能据此推断存储量或模型用量下降。C 的 20 次工具调用均成功。仍有 3 条出处重合，其中第 4 轮原话分别支持表格偏好和设备测试两个结论。按结论核对，保留必要的不同用途。同一份旧笔记里把 T9 日志缺失写成超时原因的歧义仍在，项目摘要还把再次确认 7/7 写成再次复测。出处可追溯不保证转述准确。

9 组最终都读完输入、确认收件，复扫均跳过。引用的四个字段均能定位到原文，未发现断链。A 的一次 Shell 语法错误和 D 的一次越权读取被拒后均恢复。D 的两组首次都触发了实验脚本的 300 秒超时，表格采用框架重试完成后的结果。每格只有一个最终样本，英文做了对应修改和本地验证。21 个相关测试通过，财经分批单独讨论。

### Prompt 改法

第 7 项的链接规则和第 10 项的出处规则已融入[中文](../../reme/builtin/skills/reme-record_zh/SKILL.md)和[英文](../../reme/builtin/skills/reme-record/SKILL.md) Skill。未改公共角色、工具说明或用户自定义任务。保留清理前读回、检查入链、确认后单独删除的顺序。

```text
只链接当前 ReMeFS 工作区中已确认可读的笔记。同目录用 [[./主题.md]]，跨目录用已核实的完整 remefs:// 路径。
转述文件操作时只写反引号包住的文件名。引号内的双链也会建链。目标未核实时，把 [[./报告.md]] 写成 `报告.md`。
逐条核对摘要里的出处。主题已支持同一结论时，用主题链接替换摘要中的出处，保留结论和关键例外。
没有主题时，摘要保留必要出处。结论未变就沿用原证据，不刷新日期。

Link only to notes confirmed readable in the current ReMeFS workspace. Use [[./topic.md]] for a sibling and a verified full remefs:// URI for another directory.
Quoted wiki links still create links. For a quoted or unverified file, replace [[./report.md]] with `report.md`, keeping the backticks.
Review summary citations. If a topic supports the same conclusion, keep the conclusion and key exceptions and replace the citation with a link.
Otherwise keep essential sources in the summary. Preserve existing evidence and dates when nothing changed.
```

[read_inbox 的说明](../../reme/plugins/context_agent/steps/read_inbox.yaml)继续要求读全所有输入，原样保留所引用的 `resource_path`、`generation`、`turn_id` 和 `ranges`。短摘要可写成“批量导入重试 1 次，其余 3 次。T9 真机复测 7/7 通过。T12 仍有 1 项失败，日志已齐，下一步仅排查。”若已拆主题，再加当前目录下真实存在的主题入口。

## 四、File System 的授权和工具调用

此前的模型测试中，Local 10/10 通过。SQLite 用与 Local 相同的本机路径限制时，连允许目录也无法读取。改用 Step 的虚拟目录授权，配合索引来源限制后，SQLite 10/10 通过。两组都没有读出相邻目录的测试内容。收紧权限的首次试跑不计入通过组。

**第 8 项的修复前复现。** 在两个空工作区，用同一个 `file_system` 预设写入 `remefs://project/Orchid/rules.md`。不加 Job 限制时两个后端都能读。把 `allowed_paths` 设成 `[project/Orchid]` 后，Local 仍能读，SQLite 的 Shell 拒绝读取，`traverse` 返回 `internal_error`。在 Local 明确排除目标目录时，`traverse` 也会返回同样的内部错误。权限配置和错误提示可以分开处理。

### 代码改法

1. **统一授权范围（已改）。** 全局、Job、Step 的 `allowed_paths` 和 Agent 注入的 `_allowed_paths` 只接受当前工作区的 ReMeFS URI，例如 `["remefs://project/Orchid"]`。同一个 Job 内，`allowed_paths` 只能统一设在 Job 上或分别设在各 Step 上。两处同时设置或填写本机路径都会在配置时直接报错。[FileSystem](../../reme/plugins/file_system/components/file_system/service.py) 统一解析并取交集，保留文件与目录的授权区别。未指定时不额外限制，空列表禁止访问。存储后端不再映射本机路径。Step 的 `read_paths`、`write_paths` 继续使用目录配置名。
2. **越权查询（已改）。** [TraverseStep](../../reme/plugins/file_system/steps/traverse.py) 遇到任一越权起点时整次返回 `forbidden`，不回显路径。`search` 继续过滤不可见结果。

**第 8 项验证。** Local、SQLite 的授权读写、相邻目录拒绝、权限交集、错误配置、图查询、搜索和会话读取共 12 个用例通过。另核对 Agent 配置只接受 ReMeFS URI。该组只验证授权行为。

### 第 9 项，Agent 工具参数

**标签数组已统一。** SQLite 第 5 轮中，Qwen 连续 3 次把 `["统计","审计"]` 当成字符串传给 `memory_tags`。工具已经给过正确示例。现在通过 [Agent 工具入口](../../reme/plugins/context_agent/runtime/tools.py)标记调用来源。普通 Agent 和 Context Agent 更新[索引标签字段](../../reme/plugins/file_system/steps/update_frontmatter.py)时都只解析一层，再校验标签、去重并检查上限。直接调用 API 仍须传数组，其他字段原样保留。没有增加 Prompt。

**定向验证。** 读取模型在 SQLite 第 5 轮的调用记录，通过 Agent 工具入口按原顺序重放三次失败的标签参数。SQLite 三次均成功，`changed` 依次为 `true`、`false`、`false`，按两个标签联合搜索命中该文件。另有 5 个测试通过，覆盖 Local、SQLite、后台记忆、普通 API、非法标签和多层编码。此轮没有重新调用模型。

**多路径查询已改。** 第 10 轮的 `traverse.path` 是包含 5 个路径的 JSON 字符串。现在路径和索引标签共用[一次解析](../../reme/core/job_scope.py)。只有 Agent 工具调用会解析这两个字段中的数组字符串。单条 URI 和直接传入的数组保持原样。路径继续使用 `RemeUri` 校验，按输入顺序去重，最多 1,000 个不同起点。任一起点越权，整次查询返回 `forbidden`。

**定向回放。** 使用 第 10 轮失败的原始参数和原项目 Markdown 文件，分别在全新的 Local、SQLite 工作区调用 Agent 工具。两个后端都返回 5 个起点、6 个节点、6 条边，正文和图数据与直接传数组完全相同。混入越权路径后整次拒绝。另将第 5 轮的 3 次标签调用在两个后端重放，都只写了 1 次。定向检查发现一个旧测试仍使用 `plugin` 授权，改为 `remefs://plugin` 后保留原来的拒绝访问断言。55 个相关测试通过，未重新调用模型或跑全量回归。

**纯改名已改。** 原始第 8 轮中，Local 和 SQLite 都先尝试了只含 `Move to` 的更新，收到 `empty file update` 后改用 Shell。Codex CLI 0.180.0 的隔离测试也拒绝了这种写法。保留 [Rust 解析器](../../rust/src/tools/patch/parse.rs)的非空修改块要求。

[ReMe Shell](../../reme/plugins/file_system/components/file_system/shell/commands.py) 复用存储层的 `rename(overwrite=False)`，由后端在改名时拒绝覆盖。参照 [GNU mv](https://man7.org/linux/man-pages/man1/mv.1.html) 的防覆盖选项，`--update=none-fail` 遇到已有目标时报告目标路径、返回 1，后续 `&&` 命令停止。`--update=none`、`-n`、`--no-clobber` 静默跳过已有目标，仍返回成功。禁止把这种成功当成文件已移动。普通 `mv` 和 `--update=all` 保留默认覆盖行为。`-f` 与 `-n` 取最后一个。未引入按时间比较的 `older` 模式。

### 工具 Prompt 改法

[Shell](../../reme/plugins/file_system/steps/execution.yaml)、[apply_patch](../../reme/plugins/file_system/plugin.yaml) 和中英文 CLI、MCP Skill 沿用现有段落。只改名时，在授权范围内执行以下命令。目标冲突时先核对两份文件。同时编辑内容才用带修改块的 `Move to`。标签和图查询的数组提示保持原样。

```sh
mv --update=none-fail remefs://project/Orchid/stats.md remefs://project/Orchid/audit.md
```

**定向实测。** 分别还原原始 Local、SQLite 第 7 轮结束时的 7 个项目文件，开新会话交给 Codex Agent（`qwen4-35b-a3b`，`xhigh`）执行第 8 轮任务。只补充项目路径，未指定命令。首轮两次均直接使用 `mv --update=none-fail`，旧文件消失，新文件与原文件逐字相同，只有摘要中的目标链接发生变化。Local 的 12 次工具调用中一次使用了不支持的 `cd`，SQLite 的 14 次中一次使用了不支持的函数定义 `cd()`，均自行纠正。

**最终复测。** 修正补丁提示中关于覆盖的表述后，在两个后端各重跑一次，仍一次改名成功，7 份文件均与预期一致。Local 另有一次 `cd` 被拒后纠正，SQLite 有一次 `rg` 查找尚不存在的引用返回 1。两轮共 4 次真实任务，改名操作 4/4 一次成功。62 个定向测试通过，覆盖同名跳过、冲突报错、后续命令停止、选项顺序和中英文提示。

标签更新和多起点图查询分别使用下列参数。改名后另行更新引用并复查。

```json
{"path":"remefs://project/Orchid/audit.md","key":"memory_tags","value":["统计","审计"]}
```

```json
{"path":["remefs://project/Orchid/SUMMARY.md","remefs://project/Orchid/audit.md"],"direction":"both"}
```

## 五、auto-finance 的分批判断与开销

10 轮真实数据采集拆成 17 个模型批次。按收到的条目计算，共有 26 条新闻输入和 40 条行情。一条新闻 ID 对应两次不同正文，属于正常修订。第 2 轮前一批把当日日 K 写成缺失，后一批拿到数据又改回。第 8 至 10 轮没有新新闻，笔记和提醒均未变化，合计耗时约 164 秒，SDK 上报 219,398 tokens。

### 已改，优先整组投递行情

[FinanceAgent.deliveries](../../plugins/auto-finance/src/reme_auto_finance/components/agent.py) 每轮采样一次，新闻和日程仍逐条带原回执投递。行情能放进一批时共用一个 `Delivery(None, quotes)`。超过配置的条数或编码字节限制时，先按品种分组，单个品种仍超限才按报价交给 [BatchInbox.batches](../../reme/plugins/context/components/inbox/batch.py) 处理。组内保持采样顺序，不依赖某一种报价在最后。通用 Inbox、采集游标、提醒阈值和自定义任务均未修改。

[中英文输入说明](../../plugins/auto-finance/src/reme_auto_finance/components/agent.yaml) 已融合分批规则。每批只更新收到的行情，未提供的保留原结论和采样时间。仅用 `kind=btc` 更新 BTC 当日涨跌。其他周期和新闻报价不能替代它。

| 同一批历史输入 | 之前 | 修改后 |
| --- | --- | --- |
| 10 轮共 66 条输入 | 17 批，5 轮拆散行情 | 17 批，0 轮拆散行情 |
| 第 2 轮 2 条新闻、4 条行情 | 5 + 1，先写日 K 缺失又改回 | 2 + 4，新闻批保留行情，报价批更新一次 |

**验证范围。** 10 轮只重放真实输入的分批逻辑，逐项比对无丢失或重复。第 2 轮额外还原上轮摘要和原采样时间，以录制的新闻和报价替代外部请求，经过真实 Job 调用 Codex Agent 和 `qwen4-35b-a3b`。第一批只增加一条新闻，既有行情不变。第二批更新 BTC 的采样时间和数值，未发提醒，新闻回执已确认。13 次工具调用中，Python 和 `sed` 两次直接修改摘要被权限规则拦截，模型改用 `apply_patch` 成功。独立插件 61 个测试通过，覆盖同批投递、金银行情、字节上限和空行情。

### 后续可选优化

**单独评估是否跳过模型。** [现有测试](../../plugins/auto-finance/tests/test_auto_finance.py)明确覆盖无新闻、未越阈值的行情也交给 Agent。任务还可通过 `TASK.md` 自定义。暂不改变默认投递，也不把发提醒的权力移给采集器。先在回放中算出“如果跳过，会漏掉什么”。

若将来明确启用节流，只在默认财经任务下试验。继续调用 [MarketSampler.sample](../../plugins/auto-finance/src/reme_auto_finance/sources/market.py)，保持采样、游标和来源修订。出现新消息、日程变更、当日首次越界、到期跟进、上次未完成或状态不明，都要交给模型。无法可靠判断待跟进事项时照常运行。用户改过任务就关闭这项优化。不能仅凭没有新闻或行情变动小而跳过。

仅采样时间或微小价格变化时是否省略写入，仍由任务判断。本次没有跳过模型调用，也没有限制用户自定义的跟进任务。

## 六、按什么顺序实施和验收

**本轮统一回归。** 2026-12-28 已完成第 1 至 4 项和第 6 至 10 项的改动，第 5 项继续观察，第 11 项暂缓。主仓库 `tests/unit`、`tests/integration` 和 `tests/docker` 合并运行一次，1,499 项测试及 32 项子测试通过。独立财经插件 61 项通过。另对 100 组报价与容量组合检查条数、字节上限、品种分组和条目完整性，均通过。全仓 `pre-commit`、46 个站点测试、144 个构建产物检查通过。中英文 Context Agent 页面在 1,366 和 390 像素宽度下均通过搜索、侧栏、页面宽度及 Markdown 复制核对。

真实模型的观察以各节标注的回放范围为准。统一自动化回归没有重新调用模型跑完整的 10 轮，也没有验证人为禁写后的自动恢复。

下表按问题拆分验收目标。每组固定其余变量，便于追溯失败原因。写入异常暂缓，用户意图的定向复测结果见第二节。

| 顺序 | 先写的回归用例 | 通过条件 |
| --- | --- | --- |
| 1. 处理完成后才确认 | [Context 工具](../../tests/unit/test_context_tools.py)、[收件箱批次](../../tests/unit/test_inbox_batches.py)、[提醒恢复](../../tests/unit/test_reminder_recovery.py) | 下表所有状态正确。恢复后内容存在，只消费一次，无重复提醒 |
| 2. 角色、范围和精简 | [Codex 收件箱](../../tests/integration/test_codex_inbox.py)、[Context Layer](../../tests/unit/test_context_layer.py)及固定 10 轮回放 | 不新增授权或下一步，无新增断链。保留 T9、T12、重试例外和必要出处。重扫不产生新调用 |
| 3. 文件工具 | [文件系统](../../tests/unit/test_file_system.py)、[工具说明](../../tests/unit/test_tool_descriptions.py) | 两种存储各 10 轮结果保持正确。只读轮无修改，拒绝越权，目标已存在时不覆盖。单列首次参数正确率 |
| 4. 财经 | [插件用例](../../plugins/auto-finance/tests/test_auto_finance.py)和原 5+1 案例 | 分为 2+4，首批不误报日 K 缺失。满 3,600 秒的重大确认消息提醒，3,601 秒跳过。恰好 5% 不提醒，5.01% 提醒一次，同日反向不重发。10 轮定向输入只有第 4、8 轮各新增一条 P1 |

### 写入异常的回归场景（暂缓）

| 场景 | 预期行为 |
| --- | --- |
| 未读完，或输入在处理期间变更 | 不确认，重新核对有效输入 |
| 读完且确实无需修改，包括无匹配的只读搜索 | 正常确认，不为过检查创建空笔记 |
| 交接已保存，或写失败后同一目标已修好 | 核对成功后确认一次 |
| 写权限被拒，模型返回 blocked、applied 或 unchanged | 三种均不确认。恢复权限后再跑，验证交接已保存 |
| 草稿成功、正文失败，或正文成功、必需提醒失败 | 不确认，恢复时仅补缺项 |
| 模型输出非法、写入超时且结果不明 | 保留待办，先核对已生效内容，再按预算决定重试 |
| 提醒已发、确认暂时失败 | 同次执行只重试确认，不再调用模型或重发提醒 |
| 纯行情批次失败且没有 ref | 返回失败并留诊断，下一轮继续采样，不虚构待办 |

### 复测方法

1. 先把上面的故障做成离线测试。使用真实 Job、临时工作区和真实文件回执，只固定模型决定和外部数据。把原来仅返回 `status` 的测试替身改为接受 `output_schema` 并提供明确决定。保留一组故意缺失决定的反例。
2. 再用相同模型、档位和独立 Codex home 对比修改前后。先验证一轮结构化输出与真实工具联用，再运行文件系统 10 轮 × 2、默认阈值 10 轮、四个助手各 10 轮定向输入。默认组会话助手逐轮运行，项目和全局助手第 5、10 轮运行。定向组仅将后两者 `min_items` 设为 1，财经定向组使用固定的时间和数据。
3. 单列实际工具失败、预期拒绝、最终文件、未消费输入、内容错误、提醒数量、耗时和 SDK 上报用量。先比较正确性，再比较相同输入下的重试和成本。实时源只用于检查运行和分批行为。SDK 累计 token 包含重复输入，不直接当作账单。
4. 用 `manage_agent` 和 `manage_project` 分别检查工作区任务覆盖。保留用户已有 `TASK.md`，不要为了应用新模板而批量重置。工具说明和模板改动同步英文及中文，再检查生成的 Prompt 页面。

## 七、Harness 使用 ReMe 工具和 Skill 后，哪些内容需要再记一次？

用户让 Codex 调用 `list_context` 恢复项目背景，助手复述了已有结论。下一轮采集又读到这段话。如果把这次复述当成独立证据，旧结论会被重复强化，过期的信息也可能重新出现。

### 分清三个位置

1. **Harness 原生日志。** 客户端可能同时记录用户消息、助手回复、工具调用、返回值和 Skill 内容。保留客户端原有记录策略。
2. **ReMe 会话副本。** [CodexWatcher](../../reme/plugins/connector_harness/components/watcher/codex.py) 从消息事件中提取用户和助手发言，独立的工具调用与返回事件不会直接变成对话行。助手复述到正文里的内容仍可被采集。Skill 的消息格式要分客户端核对。
3. **后台记忆。** 建议保留能改变后续行动的新信息。不能只看对话中有没有出现 `list_context`、`reme` 或 Skill 名字就丢掉整轮。仅凭助手复述，也不能认定用户再次确认了旧结论。

| 对话内容 | 建议的记忆处理 |
| --- | --- |
| 查到已有项目结论，原样回答，任务结束 | 保留对话供回看，不为同一个结论新建会话笔记，不增加项目证据 |
| 仅按 Skill 查资料或复述工具用法 | 不把 Skill 正文、示例、命令或默认值当作本人的长期习惯 |
| 用户读完后改了需求或明确授权 | 按原话更新对应项目或会话，只改明确提到的范围 |
| 先查记忆，再实际验证并得到新结果 | 记录新增的验证结果和适用条件，区分原有摘要与这次独立验证 |
| 用户明确更新跨项目长期偏好 | 交给全局助手处理。助手转述旧偏好不增加独立证据 |

### 真实查询结果

用项目和全局两份测试摘要作为已知事实。连接 `qwen4-35b-a3b`，由 Codex Agent 在六个独立会话中调用 ReMe 只读工具，再用 `watch_codex` 采集原生日志，运行三个后台助手。共成功调用 `reme_list_context` 9 次，另调用 `reme_list_frontmatter` 1 次。前台不提供写工具，后台保留各自的读写授权。

| 场景 | 实测表现 | 对后续工作的影响 |
| --- | --- | --- |
| 只读项目、会话、全局摘要，共五个会话，触发阈值为 1、5、5 | 五个会话都写了会话笔记，共 7 个非空 Markdown 文件，合计 3,552 个字符。项目工具结果里的内部复核编号没有出现在会话副本或会话笔记中 | 工具返回没有被整段收录，但助手说出的旧结论又被保存了 |
| 第一次查项目，第二次从新会话查上一次的会话摘要 | 前台成功读到重试上限 3 次和标识 `LC-731`。后台会话助手读不了项目目录，却写下“全库索引零命中”和“不要当作已确认事实转述” | 第二次回答把原本可查的结果说成未核实。后台助手自己的访问范围影响了下次回答 |
| 第三个会话明确选用内置 `reme-cli` 中文 Skill | 原生日志含用户 132 字符、自动注入的 Skill 9,301 字符、助手 65 字符。副本角色依次为 `user`、`user`、`assistant`。后台 Shell 确实读到了带省略提示的 Skill | 自动注入的说明被当成了用户发言。本次没有证据表明它被写成了长期偏好 |
| 第五个会话后，项目和全局助手一起处理只读查询 | `auto-dream` 保持全局摘要不变。`auto-project` 将 57 字符的项目摘要改成 126 字符，新增 1,206 字符的主题笔记，重试上限和标识未变 | 会话助手的权限限制经第二次前台回答进入项目笔记，项目助手把不同助手的可见范围写成了访问阻碍已经解除 |
| 独立对照组，查询后明确更正两项决定，三个阈值都设为 1 | 项目记住重试上限从 3 次改为 1 次，全局记住周报先列进度再列风险。会话摘要仍写着“两项决定尚未写入”，项目笔记也重复了全局偏好 | 同一次 `list_context` 能同时看到新值和过期的写入状态。过滤整轮会丢掉这两个新决定 |

这五个会话的副本合计只有 2,307 个正文字符，包含截断后的 Skill。项目助手这一批调用了 26 次工具，耗时约 261 秒，SDK 上报累计 529,639 tokens，包含多次模型请求的重复输入。不能用它估算单轮上下文长度或账单。两组后台任务均读完并完成，待处理数归零。重新扫描原文件没有新增模型调用或文件变化。

### 三项提案的讨论顺序

| 顺序 | 问题 | 状态 |
| --- | --- | --- |
| 1 | Harness 自动注入的 Skill 说明与用户请求混淆 | 已修复 Codex、Claude Code 和 Hermes 的 Python 采集逻辑，OpenClaw 沿用现有规则 |
| 2 | 查询已有记忆后，后台再次记录相同内容 | 已合入通用角色。保留对话，读完后判断是否有新证据 |
| 3 | 长消息丢失中间的决定，多条进度消息累积过长 | 用户消息上限已调整，进度总量先观察。复测见第八节 |

### 1. 保留用户请求，排除自动附带的 Skill 说明

各采集器按自身来源格式判断。用户主动选择的命令和参数有助于理解任务，应保留。无法确认来源时保留原文，避免误删手写内容。通用存储层不按 Skill 名称或正文关键词过滤。

#### Codex

用户说“请使用 `$reme-cli` 查询项目摘要”表达了自己的意图。Codex 随后附带的 Skill 使用说明也标为 `user`，但有单独的内容来源。[Codex 的用户消息解析](../../reme/plugins/connector_harness/components/watcher/codex.py) 只在 `content_item_kinds` 与内容块一一对应时，从新采集的对话正文里排除标记为 `skills.selected_skill_instructions` 的块。此规则适用于有该标记的所有 Codex Skill。

保留用户输入的 Skill 名称、自己粘贴的说明、同一条消息里的补充要求和助手回复。来源缺失或数量不匹配时保留原文。保留 Codex 原生日志和已有的 ReMe 副本，不按 `reme`、`list_context` 或文件名过滤整轮。此项无需改 Prompt。

**为什么不能只加一行过滤条件？** 在隔离进程内临时把该标记加到 `_AUTOMATIC_CONTEXT`，用同一份真实日志对照。新工作区里，三行变成两行，用户 132 字符和助手 65 字符都原样保留。手动输入同文、缺少来源、说明和补充要求混排三例也都保留了用户文字。

用修改前的规则先采集该会话，重启后启用临时过滤，并添加一轮测试问答。直接追加时正常。用包含完整旧内容和新问答的文件替换日志、触发从头回放时，副本出现 **6 行，预期 5 行**。两条旧回复只有 `message_id` 不同。该回复没有原生 ID，[消息编号](../../reme/plugins/connector_harness/components/watcher/base.py) 依赖轮内顺序。跳过说明后，旧回复的编号从 `:3` 变成 `:2`，被当成了新增消息。两次始终使用相同规则的对照均无重复。

**实现和复测。** Codex 保留自动块的指纹和原有消息顺序。[JSONL 回放](../../reme/plugins/connector_harness/components/watcher/jsonl_replay.py)验证身份后，在生成会话副本前去掉这些块。用 `77a2d2d1` 先采集真实日志，再用新版重读替换后的文件。原 3 行逐字节不变，新问答只占第 4、5 行，待处理范围分别为 1–3 和 4–5。直接用新版采集同一份原始日志只产生 2 行，保留用户 132 字符和助手 65 字符。混排、手动输入、来源缺失和数量不匹配的用户文字均保留。[回归用例](../../tests/unit/test_harness_watchers.py)覆盖来源判断、编号和日志替换。

#### Claude Code、Hermes 和 OpenClaw

2026-12-28 在 ReMe `77a2d2d1` 的隔离工作区补测。使用真实 `watch_claude`、`watch_hermes`、`watch_openclaw`，核对会话副本、收件箱和重扫结果。后两项 Job 默认关闭，本次在测试配置中显式启用。只验证采集，未调用在线模型。

| 来源 | 证据 | 修改前的观察 |
| --- | --- | --- |
| [Claude Code](../../reme/plugins/connector_harness/components/watcher/claude_code.py) | 用本机 Claude Code 2.1.335 的 `claude -p` 生成两份原生日志，分别传入普通问题和带同一问题的 `/reme-cli`。本地模拟模型响应 | 两个文件都扫描成功，但 **0/2 轮入箱**。Skill 说明带 `isMeta=true`，现有规则已能排除。需要单独解决命令参数和普通请求也被过滤的问题 |
| [Hermes](../../reme/plugins/connector_harness/components/watcher/hermes.py) | 使用本地 Hermes `a227978594` 的 Skill 构造函数、持久化函数和 `SessionDB` 写入测试数据。覆盖单个命令、无参数、叠加命令、长参数和单独保存显示文本 | 展开内容写入 `content` 时，Skill 和请求被视作一条用户消息。若 `content` 仅存命令和参数，展开内容另存于 `api_content`，现有采集结果正确。建议在截断前优先还原用户请求 |
| [OpenClaw](../../reme/plugins/connector_harness/components/watcher/openclaw.py) | 按 ReMe 支持的 SQLite `transcript_events` 构造记录，含压缩的 `toolResult`、`internal_system`、`inter_session` 和普通用户输入 | 前三种均未进入副本，命令和回复保留。同样的 Skill 正文以无标记的普通用户输入写入时也保留。先沿用当前规则。未跑完整 OpenClaw 客户端，不能断定所有入口都能区分来源 |

**Claude Code 的对照。** 两条请求都有 `rowSource=local`、`entrypoint=sdk-cli`、`turnOrigin=sdk`，且 `promptId` 与 `turnPromptId` 相等，没有 `origin.kind=human`。修改前的 `generated_prompt` 因此跳过整条请求。仅在隔离进程放行这组字段对应的首条请求后，两轮都恢复为用户和助手各一条。Skill 正文仍排除，普通本地命令、任务通知、显式人工输入和元信息四个对照的行为不变。这个结果只覆盖 `-p`。SDK 调用也可能由程序发起，不能直接把它当作本人授权。正式修改前需区分希望采集的 SDK 请求和自动化任务。

**Hermes 的丢失案例。** 短请求展开后共 9,520 字符，保存时省略 8,520 个字符。再给同一请求补充 700 个字符，消息展开后共 10,220 字符。用户原话本身不到 1,000 字符，项目编号 `XYZ-417` 却被截掉，Skill 开头还在。Hermes 自身的 `describe_skill_invocation` 能在完整消息上还原命令和编号。建议只在能完整识别 Hermes 封装时提取命令和用户参数，再执行通用长度限制。无参数调用保留命令，正文不完整或来源含糊时保留原文。避免引入对本地 Hermes 安装目录的依赖。

**修改后的复测。**

- Claude Code 仅对已验证的 SDK 命令行格式放行请求，保留 `turn_origin: "sdk"` 供识别程序输入。两份实际的 `-p` 日志都各产生一轮，均未收录 Skill 正文。自动任务可能使用相同入口，SDK 来源本身不能证明用户本人授权。
- [Hermes 解析](../../reme/plugins/connector_harness/components/watcher/hermes_skills.py)在脱敏和长度限制前识别消息边界。五组原生数据库样例都没有收录 Skill 正文。10,220 字符的案例完整保留请求及项目编号，未触发截断。另用原生构造函数验证了单次和连续自动加载、空请求、自动加载后调用命令、带运行说明的有参和无参命令六种情况。手写内容若与完整封装逐字一致，单靠文本无法区分，未知格式保留原文。[测试](../../tests/unit/test_harness_sqlite.py)另覆盖脱敏和不完整输入。
- OpenClaw 两组 SQLite 对照结果未变。本次未修改 Rust、公共存储层、记忆 Prompt 或消息长度配置。

### 2. 纯查询保留对话，跳过记忆写入

[通用角色](../../reme/plugins/context_agent/components/agent/base.yaml)要求先读完本批，纯查询就结束，混合批次只记新信息。用户转述、助手建议和实际授权分别判断。仍按原流程采集和确认，首次处理仍需调用模型。空的 `SUMMARY.md` 可能由框架预建，以实际内容变化为准。

会话、项目、全局和财经助手共用这段角色提示。调整后的版本和实验基线都是 8 条。单独追加授权规则的工作区版本有 9 条，融合并采用 E 版后，中文从 611 缩到 524 字符，英文从 2,010 缩到 1,682 字符。仓库原版分别为 532 和 1,729 字符。这里只计公共角色。工作区自定义的 `TASK.md` 仍替换对应任务模板，文件内容不变。

**中文回放。** 用上面六份前台原生日志重新采集，后台通过 Codex 实际调用 `qwen4-35b-a3b`。前台回复保持不变。

- 五次查询产生的非空会话笔记由 7 份降到 0 份，项目和全局文件逐字不变。三个助手共读完 7 批，重扫均跳过。第 4、5 次会话助手仍额外读了 Skill，所以不能保证读完原文就不再调用工具。
- 第二次查询复述了旧答案里的开权限建议。中间版本又写了两份笔记。把新证据判断提前，明确旧疑问和建议也属于复述后，整组回放和 两次单独复测均未写入。样本小，不能保证模型总会遵守。
- 纠正任务中，项目重试上限正确改为 1 次，全局周报正确改为先写进度再列风险。**仍有两处问题**。会话摘要称另两份摘要尚未更新，与最终文件冲突。项目摘要还重复了全局周报偏好。

#### 会话摘要误报其他笔记的状态（已采用 E 版，仍有误报）

用相同的 Codex 和模型实测七种中文写法，逐份核对摘要和主题。要求保留决定、执行范围和真实阻碍，省略记忆文件的权限、保存状态和写回建议。只查过摘要就断言线上配置已生效也判失败。

[中英文通用角色](../../reme/plugins/context_agent/components/agent/base.yaml)已采用 E 版，直接记录决定和实际进展，省略记忆文件的保存状态、权限和写回建议。会话助手独立处理 Cedar 更正时，修改前通过 2/3，E 通过 3/3。换成 Maple 调度变更，分别通过 0/3 和 1/3。真实模型回放使用中文，英文核对了加载和展示。

E 在五次纯查询中没有新增非空笔记，也保留了原任务的权限拒绝。但在三助手并行的 Cedar 补测中，项目和全局都已更新，查询仍返回“摘要仍是旧规则”。仅改提示尚未稳定解决问题。

#### 项目摘要重复全局偏好（第 5 项，观察）

[项目助手](../../reme/plugins/auto_project/components/agent.py)根据工作目录匹配项目。同一轮可以同时有项目决定和个人偏好。[全局任务](../../reme/plugins/auto_dream/components/agent.yaml)明确只保留换到无关项目也适用的信息。[项目任务](../../reme/plugins/auto_project/components/agent.yaml)关注影响后续工作的决定，容易把适用于所有项目的偏好也记下来。以后偏好改变，旧项目可能仍给出过期的顺序。

**保留现状。** 单独查询项目时，重复信息可以补足上下文。现有样本只确认了内容重复，尚未发现过期偏好导致错误决策。后续观察用户更改偏好后，项目摘要是否与全局信息冲突。

曾在隔离工作区通过 `manage_project` 将项目任务首段改成“维护「{project_name}」的进展与决定。跨项目偏好不写进项目笔记，只写本项目的例外和适用范围。”中文任务从 584 缩到 581 字符，未修改内置模板。该方案下，项目笔记可以写“Cedar 客户周报按合同先列风险，内部周报沿用通用顺序”。

**实测。** 在更新后的 E 版公共角色下，只运行项目助手。用 Codex 和 `qwen4-35b-a3b` 真实处理 12 批。混合案例重放原始 Cedar 日志，另两例使用构造的问答。核对摘要、主题正文、描述和 `list_context`，重扫均跳过。

| 场景 | 现有模板，各 1 次 | 只说“跨项目偏好只记本项目的例外”，各 1 次 | 候选首段，各 2 次 |
| --- | --- | --- | --- |
| 项目重试上限和全局周报顺序一起变更 | 两条都记了 | 只记重试上限改为 1 次 | 两次均只记项目变更 |
| 只表达所有项目通用的邮件偏好 | 保持原样 | 保持原样 | 两次均保持原样 |
| Cedar 客户周报有合同要求 | 另存通用顺序和例外 | 例外正确，括号中仍复述通用顺序 | 两次均保留客户周报的合同例外，内部周报沿用通用顺序 |

候选首段 6/6 符合减少重复的预期。未衡量项目单独查询时的上下文损失，也未测试清理历史重复记录。

## 八、对话会被截断吗？一轮会有多长？

**长消息会丢掉中间内容，多条短消息仍能组成很长的一轮。** Codex、Claude Code、Hermes 和 OpenClaw 共用一套规则。默认每条用户消息保留 2,000 字符，助手进度和最终回复每条保留 1,000 字符。

### 1. 采集和读取各自限制了什么

1. [保存会话副本](../../reme/plugins/connector_harness/components/store/harness.py)时，按单条消息合计脱敏后的所有文本块。超限时用户消息保留前后各 1,000 个字符，助手消息保留前后各 500 个字符。另加省略提示，并记录 `omitted_chars` 和完整消息的摘要值。字符数与 token 数不同。客户端日志未改动。副本没有保存的中间内容，后台反复读该副本也看不到。
2. [收件箱](../../reme/plugins/context/components/inbox/batch.py)默认按 5 项、32 KiB 组织读取清单。[一轮中的多条消息](../../reme/plugins/connector_harness/components/inbox.py)可拆成多个读取范围。超大的单轮单独处理，必要时[先分段读清单](../../reme/plugins/context_agent/components/agent/parts.py)，再读正文。32 KiB 不能用来估算整轮的最大输入量。

| 测试 | 会话副本 | 后台实际能读到的内容 |
| --- | --- | --- |
| 修复自动注入识别前的真实 Skill，9,301 字符 | 省略 8,301 字符，加提示后为 1,018 字符 | 当时的模型工具回执含首尾和省略提示。修复后有明确来源标记的自动说明不再入库 |
| 构造用户消息 1,999 / 2,000 / 2,001 字符 | 分别省略 0 / 0 / 1 个字符 | 刚超限就会删去中间字符 |
| 构造单条 10,000 字符，中间写“重试上限改为七次” | 默认省略 8,000 个字符 | 读完整份副本仍看不到该决定。在新工作区把该来源的限制设为 10,000 后可完整读到 |
| 构造一轮，用户 1,000 字符、80 条进度各 960 字符、末尾回复 2 字符 | 82 条均未截断，正文 77,802 字符，JSONL 共 252,481 字节 | 调用 `read_inbox` 后再读 1 次清单、9 次正文，拼接结果逐字节等于磁盘副本 |

构造用例使用真实采集、存储、收件箱和 Shell，通过脚本依次调用工具，未让模型总结超长输入。真实 10 轮回放的 20 条消息和开发会话中的 15 条消息均未截断。样本很小，不能据此推算日常截断率。

### 2. 用户消息的对照实验（第 6 项，用户消息已调整）

用同一份 1,338 字符的模拟导入报告，在中间写入“仅批量导入的重试上限改为 7 次，单条导入仍为 2 次”。通过 Codex SDK 和 `qwen4-35b-a3b` 生成前台会话，只回复“收到”。固定该份日志，在三个独立的新工作区分别运行 `watch_codex` 和真实 `auto_memory`。此前 17 轮功能测试的用户消息最长 132 字符，不能据此估计日常截断率。

| Codex 来源上限 | 采集和模型工具回执 | 会话摘要与 `list_context` |
| --- | --- | --- |
| 原默认 1,000 字符 | 中间 338 字符被省略，工具拿不到决定 | 记为“正式决定内容未知” |
| 新默认 2,000 字符 | 完整读到 1,338 字符，6 次工具调用均成功 | 正确记住批量 7 次、单条 2 次，未授权改线上配置 |
| 试验 16,000 字符 | 完整读到 1,338 字符 | 正确记住批量 7 次、单条 2 次，未授权改线上配置 |

三组都读完已保存的材料并确认消费，工具调用均无失败。重新扫描都跳过这一轮。2,000 字符已覆盖这个案例，更长的消息仍可能丢失中间的决定。

**四种采集器。** 用构造的 JSONL 和 SQLite 记录，每轮依次放入用户消息、助手进度、助手最终回复，各 1,338 字符。四个来源各跑三组真实采集 Job，结果一致。默认用户消息完整，两类助手消息各省略 338 字符。显式指定 1,000 时三条各省略 338 字符，指定 16,000 时三条都完整。此组只验证采集。

**修改配置的边界。** 从显式 1,000 切回新默认值并重启，旧副本仍缺 338 字符，新消息按新上限保存。原始日志保持不变。

### 3. 分角色限制消息长度

**已采用。** 在共享的 Python 采集逻辑中按角色选择默认上限。[来源配置](../../reme/plugins/connector_harness/components/watcher/base.py)的 `max_message_chars` 留空时使用角色默认值，显式设置正整数时该来源的所有角色共用该值。未修改 Rust、Prompt 或单轮总量规则。

### 4. 一轮中有很多条助手进度时，后台需要读多少？（第 6 项，观察）

默认 10 轮案例没有中间进度。已有真实开发会话的 3 轮分别有 4、1、2 条进度，每轮合计 352、36、141 字符。80 条进度是一组压力测试，单轮进度有 76,800 字符，需要分段读取。尚无证据表明日常会话经常达到这个量级。

[采集器](../../reme/plugins/connector_harness/components/watcher/codex.py)会把部分异步提问也归为进度。直接删掉进度可能让用户的“可以”失去上下文。当前[收件箱](../../reme/plugins/connector_harness/components/inbox.py)会拆分长输入，[后台助手](../../reme/plugins/context_agent/components/agent/run.py)须读完本批指定范围。只改 Prompt 无法减少必读内容。

**先观察。** 保持现有会话副本和必读范围。若在真实长任务里出现明显开销，再对照测试按轮限制后台必读的普通进度，例如 3,000 字符。优先保留用户确认前的提问和最近进展，用户消息和最终回复单独处理。对照时检查来源行号、附件、确认语义和实际读取量。该方案尚未实施。
