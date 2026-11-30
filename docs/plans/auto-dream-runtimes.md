# Auto Dream 三个记忆任务

更新日期：2026-11-30。本文记录讨论后落地到 proactive.yaml 的结构与行为。
运行方式和稳定用法见 [Auto Dream](../zh/auto_dream.md#proactive-配置中的三个记忆任务)。

## 1. 职责和配置

| Runtime | 记什么 | 写入目录 |
| --- | --- | --- |
| dream_personal | 用户明确提供或确认的偏好、背景、协作方式和长期要求 | {digest_dir}/personal/ |
| dream_procedural | 有验证结果支持、可以重复使用的方法 | {digest_dir}/procedure/ |
| dream_wiki | 有依据、值得长期查阅的概念、事实和结论 | {digest_dir}/wiki/ |

三个 Runtime 共用 memory-dream Skill 和工具实现，通过配置注入类别和搜索范围。
三个任务沿用后台 Runtime 的 low 推理等级；proactive_cc 继承同一配置。
各自初始 TASK.md 写在 proactive.yaml 的 initial_task，启动只创建缺失文件，不覆盖用户修改。
Personal 不自动改写或同步 Remy/MEMORY.md。

## 2. 扫描、snapshot 和事件收件箱

```text
每天 23:00（应用时区）扫描 daily 下全部 Markdown
    ↓
路径 + 修改时间，与 metadata/memory_dream.json 对比
    ↓
新增和修改版本 → 三个独立事件收件箱
    ↓
全部目标成功入箱，再保存本轮扫描到的版本
    ↓
各自 Agent 按 TASK.md 整理，成功后确认输入，失败保留重试
```

不用 file watch，不复制来源正文。首次扫描投递已有材料；没有新变化就不投递。
事件 ID 由路径和扫描到的修改时间生成，同一版本的重试复用相同事件。
每个文件版本一条事件，投递每批最多 20 条，各 Runtime 按自己的批量配置处理。
文件在扫描之后被修改，新版本仍会在后续扫描发现。删除来源只清理 snapshot，不删除 digest 记忆。

snapshot 记录“已投递”；收件箱回执记录“已处理”。不另外维护一套 Agent 待处理进度。
路径和修改时间是变化标识，不是正文备份；Agent 阅读文件当前内容，不重建每个历史版本。

定时发生在扫描任务上，三个 Runtime 使用 event 类型消费文件事件。
这取代最初“三个 time Runtime 各自扫描”的设想，复用现有事件消费、重试和生命周期。

## 3. 目录与工具

```text
reme/steps/proactive/connector/daily_memory.py
reme/steps/proactive/tools/list_digest_memory.py
reme/steps/proactive/tools/submit_summary.py
reme/components/proactive/runtime/skills/memory_dream.yaml
reme/config/proactive.yaml
```

工作区沿用既有目录布局：

```text
metadata/memory_dream.json
reme_agents/dream_personal/TASK.md
reme_agents/dream_personal/config.json
reme_agents/dream_personal/inbox/
reme_agents/dream_personal/outbox/notifications/
```

Procedural、Wiki 使用同样的 Runtime 目录结构。所有根路径遵循实际配置。

Agent 额外挂三个 ReMe 工具：

| 工具 | 用法 | 系统绑定 |
| --- | --- | --- |
| list_digest_memory | 无参数调用，返回 directory、全部条目的 path/name/description 以及错误诊断 | _digest_bucket：personal、procedure 或 wiki |
| search_workspace | 提供 query、limit 等搜索条件 | _search_scope：当前配置为整个 digest，也支持进一步限定某个类别 |
| submit_summary | 提供 content，直接将 P2 正文写入发件箱；空字符串不新增提醒 | 当前 Runtime 和本轮输入标识由系统注入 |

目录工具直接读取真实 Markdown，不额外维护目录缓存，不使用默认最多 100 项的文件列表。
搜索复用现有实现，在召回阶段应用目录限制；expand_links 默认开启，上下游展开也遵守同一目录范围，且先过滤再限制条目数。
模型不能覆盖注入参数。工具可以复用到不同 Runtime，不根据任务名称前缀猜类别。

关键词、正则查找和文件读写使用 Codex / Claude Code Harness 内置能力，不额外挂 ReMe 文件工具。
TASK.md 的写入范围是模型工作要求；Harness 的原生工具权限仍由实际后端 sandbox 决定。

## 4. memory-dream Skill

写法参考 [proactive-record](../../reme/components/proactive/runtime/skills/proactive_record.yaml)，
采用同目录的中英文 YAML 结构，中文定稿后英文对齐。

1. 按 TASK.md 提炼本轮材料中的相关信息，核对来源和时间。
2. 查看完整记忆目录，使用内置关键词、正则搜索和 ReMe 搜索找候选，阅读正文；根据结果判断是否需要沿相关内容、上下游链接继续展开，信息足够时进入整理。
3. 同主题优先更新，无合适条目再新建；不重复已有内容。
4. 写入简洁正文、准确的 name/description、来源与有意义的关联链接。
5. 回读检查事实、范围、冲突、重复、文件头和链接；外部修改先重读再合并。
6. 概括实际修改，按 TASK.md 决定是否提交可提醒摘要。

同一份材料包含多种记忆类型时，只收录 TASK.md 对应类别；其他类别的内容按需用作上下文或链接关联，不重复复制。

文档格式约定：

| 项目 | 要求 |
| --- | --- |
| 新建文件名 | 小写英文，多个单词用下划线连接，表达一个稳定主题，例如 communication_preferences.md |
| name | 与去掉 .md 的文件名一致，不含目录 |
| description | 一句话、大白话、简洁准确地概括正文，随正文更新 |
| 正文 | Markdown 标题、分节和列表按内容组织，简洁完整地写清有效信息、适用条件和依据 |

同主题原地更新，保持已有文件名稳定；确需更名时检查并修复引用。name/description 使用正确转义的带引号 YAML 字符串，
回读时用解析器核对实际值。以上是共享 Skill 的 Agent 工作要求，未增加 Runtime、工具或 schema 的强制校验。

同一对象、同一适用范围，新信息明确替代旧信息时，删除冲突旧表述，写入新表述。
新旧依据原始表态或生效时间，不依据文件修改时间；保留其他有效内容。
范围不同或只是补充条件时不强行替换。不把推测写成事实，不重新收录用户要求忘记的内容。
未验证的尝试留在来源材料，确需提及时明确“尚未验证，不能确认是否有效”；失败结论需要实际验证依据和适用条件。
正文以当前有效信息为主，必要的时间和来源保留，避免反复复述已被替代的说法。
最终回复说明修改和路径；submit_summary 只写最值得告知的变化，路径、命令和测试细节留在最终回复中。

公共执行提示统一提供实际工作区，三个 TASK.md 不写死本机路径。输入和工具返回的文件路径相对于工作区；
记忆正文使用标准 Markdown 链接 `[说明文字](相对路径.md)`，写入时换算为相对于当前文件所在目录的路径。
例如，从 `digest/personal/偏好.md` 关联 `digest/wiki/写作.md`，写成 `[写作方法](../wiki/写作.md)`。
来源说明证据，关联说明相关主题、前提、后续步骤或应用场景。不为凑链接制造关系。
图索引将普通相对 Markdown 内联链接解析为工作区相对路径，保留 `[[工作区相对路径.md]]` 的既有字面语义；大文档仍使用轻量处理。
现有移动文件的自动重定向仍按原 wikilink 语义处理，普通 Markdown 链接需核对引用。

扫描、snapshot、事件确认、文件工具执行和提醒投递属于系统职责；Skill 描述整理方法。

## 5. 摘要与 P2

```text
submit_summary(content="已将默认沟通语言更新为中文，并合并重复偏好。")
```

- 完成记忆修改和回读校验后，按 TASK.md 判断是否调用一次工具。没有内容修改时不提交。
- 非空正文直接持久写入发件箱，系统固定赋予 P2，不提供 priority 或 notify 参数。
- 同一轮相同正文重复提交不会重复入箱；不同正文会报错，避免覆盖已经排队的提醒。过期调用不能提交。
- 不调用或提交空内容不新增提醒，也不撤回已经入箱的提醒。
- 不暂存摘要，不另外生成 Markdown，不进入 daily；复用现有 Outbox、Remy Inbox 和投递机制。
- 已入箱的提醒独立投递，后续模型出错不撤销，投递失败或重启后继续重试。P2 不代表立即展示或用户已读。

memory-dream 不绑定 proactive-record。普通 proactive-record 任务继续使用原来的每日记录协议。

## 6. 一个 Personal 例子

本轮原文：用户明确说“以后改代码，先给我中文方案，确认后再动手”。
已有沟通偏好条目写过“技术沟通优先中文”。Agent 读取目录与正文后，将新要求补充到同一主题，
保留原偏好，并链接原始对话及确实相关的代码修改流程。

最终摘要：“补充了协作偏好中的实施前确认要求，并关联代码修改流程。”
值得告知时调用 submit_summary；如果规则、来源和关联都已存在，就不修改、不提醒。

## 7. 旧流程和验证范围

default 配置的 auto_dream / dream_cron 保留；proactive 配置使用新的三个任务，不同时运行两条写入链。
不删除旧 daily、digest、dream catalog 或用户工作区文件。新 snapshot 与旧 dream catalog 分开。

单元测试覆盖：版本扫描、三路投递、失败不推进 snapshot、重试去重、重启后继续扫描、
完整目录与文件头诊断、注入搜索范围、无摘要静默、直接入箱、固定 P2、重复与过期提交、
模型失败后保留已入箱提醒、重启恢复，以及标准 Markdown 链接与大文档处理。
单元测试使用临时工作区和模型替身；Codex 真实模型的模拟测试见下方第 8 节，Claude Code 后端尚未实跑。

实现入口：

- [配置](../../reme/config/proactive.yaml)、[memory-dream Skill](../../reme/components/proactive/runtime/skills/memory_dream.yaml)
- [扫描投递](../../reme/steps/proactive/connector/daily_memory.py)、[目录工具](../../reme/steps/proactive/tools/list_digest_memory.py)
- [摘要工具](../../reme/steps/proactive/tools/submit_summary.py)、[Runtime](../../reme/components/proactive/runtime/proactive.py)
- [功能测试](../../tests/unit/test_memory_dream.py)

## 8. 2026-11-30 真实模型模拟测试

在独立临时工作区准备人造测试资料，使用真实 Codex / qwen4-max 执行三个 Runtime。
9 个原生会话均确认推理等级为 low，9 次执行全部成功。手动触发原扫描 Step，索引在轮次边界刷新。

| 阶段 | Personal | Procedural | Wiki | 提醒 |
| --- | --- | --- | --- | --- |
| 8 份 daily、4 份已有条目 | 修正默认语言、保留有效偏好、遗忘具体口味、跳过临时要求 | 更新已验证的方法、保留使用前提和失败边界 | 更正 snapshot 已投递与回执已处理的区别，补充互链 | 各 1 条 P2 |
| 重复同一批输入 | 无修改 | 无修改 | 无修改 | 无新增 |
| 新增 1 份包含三个新主题的 daily | 新建长期学习安排 | 新建 Markdown 链接检查方法 | 新建 BM25 与向量检索概念 | 各 1 条 P2 |

首轮更新 4 份记忆，新主题阶段只新建 3 份记忆。9 份 daily、三个 TASK.md 和 Remy/MEMORY.md 保持不变。
最终 18 个本地 Markdown 链接均可定位，实际 search_workspace 能展开标准 Markdown 出入链，且邻居限定在 digest。
6 条 P2 均已交付测试 Remy 收件箱。最后再次扫描，投递新版本数为 0。

当次测试的核心流程符合预期，同时发现三处输出质量问题，测试结果如实保留：

1. 新建方法的 description 包含未加引号的 ` #锚点`，YAML 将其当注释，目录与搜索元数据少了后半句。应给 name/description 正确加引号，并核对解析后的完整值。
2. 一个未验证的设想被写成“不是有效方法”，应改为“尚未证实有效”，避免将缺少验证写成否定结论。
3. 提醒摘要为 104–268 字符，夹带路径、命令和过程细节，应只概括最值得告诉用户的变化。

上述结果来自调整前的 Skill，原始模型产物未人工修饰。随后仅更新共享 Skill，明确上述格式、证据和提醒要求。
默认配置未启用向量库，验证范围是 BM25 与链接展开；
语义召回质量、Claude Code 后端和 Chat 最终展示提醒的决策尚未覆盖。

## 9. 文档格式 Prompt 修订与复测

共享 Skill 已明确文件名/name、单句 description、Markdown 正文层次、YAML 引号及解析回读，
并补充类别边界、未验证尝试的保留方式，以及最终回复与提醒正文的分工。中英文同步，未增加 Runtime 或工具校验。

第一版复测虽改善命名与 YAML，仍出现未验证措辞过强、提醒携带命令，以及 Wiki 跨类别复制的问题。
随后仅将共享 Prompt 写得更直接，补充类别边界和短提醒例子，再用相同 9 份 daily、4 份初始条目做最终复测：

- 三个 Runtime 真实执行两轮，共 6 次成功；原生会话均确认 qwen4-max / low。
- 首轮更新 4 份已有条目、新建 3 份条目，每个类别各新建一个对应主题。
- 修改后的 name 均与现有文件名去掉 .md 后一致；新文件均为英文下划线命名，文件头字符串加引号且解析完整。
- 未验证的 GPU 猜测未写成失败结论；Wiki 未重复收录个人安排和操作方法。
- 17 个本地 Markdown 链接均可定位。3 条 P2 提醒分别为 83、100、75 字符，没有路径、完整命令或测试数字。
- 重复输入后 0 修改、0 新提醒；再次扫描投递 0 个新版本。daily、TASK.md 和 Remy/MEMORY.md 保持不变。

134 项相关单元测试通过。以上是这批样例的实际结果；这些约束仍由 Agent 按 Prompt 执行，不是系统强制保证。
