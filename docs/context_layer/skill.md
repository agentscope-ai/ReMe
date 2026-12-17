# Skill · 怎样写一份有用的记录

Agent 初始化时按 `app_config.language` 从安装包读取技能正文。`zh`、`zh-CN`、`zh_TW` 等中文设置加载 `_zh` 版，其他语言和空值加载英文版。工作区无需保存技能副本。

| 技能 | 谁使用 | 英文 | 中文 |
| --- | --- | --- | --- |
| `reme` | 三个 AgentWrapper 自动加入通用工具说明 | [原文](../../reme/builtin/skills/reme/SKILL.md) | [原文](../../reme/builtin/skills/reme_zh/SKILL.md) |
| `record-skill` | 三条流程整理记录 | [原文](../../reme/builtin/skills/record-skill/SKILL.md) | [原文](../../reme/builtin/skills/record-skill_zh/SKILL.md) |
| `index-skill` | 三条流程维护标签和链接 | [原文](../../reme/builtin/skills/index-skill/SKILL.md) | [原文](../../reme/builtin/skills/index-skill_zh/SKILL.md) |
| `reminder_skill` | Dream-Global 判断是否提醒 | [原文](../../reme/builtin/skills/reminder_skill/SKILL.md) | [原文](../../reme/builtin/skills/reminder_skill_zh/SKILL.md) |

在[配置](./config.md#config)的 `skills` 中只填任务技能名，例如 `[record-skill, index-skill]`，无需加语言后缀。每批执行前，Context Agent 读取最新的 `TASK.md`，按配置顺序附上技能正文和本批说明。切换语言并重启后，已有的 `TASK.md` 保留原文。

<a id="record"></a>

## 1. record-skill · 单文件或同目录索引

三条流程都使用[准备阶段](./agent.md#prepare) 提供的 `OVERVIEW.md` 作为入口。先读入口和相关详情，核对证据。没有值得补充、更正或删除的内容时，保持文件原样。即使首次执行时只有文件头，也不填占位正文。例如用户随口说「好的」可以跳过，若这句话确认了待定的发布方案，就记录决定。保留用户手写内容、来源字段和仍有效的结论。

| 形态 | 什么时候用 | `OVERVIEW.md` 的正文 |
| --- | --- | --- |
| 单文件 | 一次能读清主题、现状和依据 | 所有内容写在这一份文件里，包括已确认的结论、尚未解决的问题和下一步。见[完整例子](./context_agent/auto_memory.md#output) |
| 同目录索引 | 多个主题需要分别查阅，或大量细节让进展难以找到 | 正文改成索引。每份详情用一个相对链接和简短说明，所有文件平放在同一目录 |

例如，随着复现日志增加，把原来的验证结果移到 `verification.md`，把重现条件和排查步骤移到 `reproduction.md`。入口保留文件头，正文改成下面的索引。

```markdown
# Shell 输出重定向排查

- [验证记录](./verification.md) 已通过的管道用例和测试环境。
- [复现步骤](./reproduction.md) 重定向失败的触发条件、待核实的路径和权限。
```

**写入顺序**

1. 单文件直接写正文。拆分时先把内容和对应依据写到各份详情，读回确认没有遗漏，再将入口正文替换为索引。沿用已有文件名，不建下级目录。
2. 核对入口中的每条链接，按需用 [index-skill](#index-skill) 维护标签和关联。修改已有文件使用各自的最新版本。
3. **入口摘要缺失或过时时，调用 [update_frontmatter](./tool.md#update-frontmatter) 更新 `description`。** 用几句话概括整份记录的主题、结论和当前进展。有明确的阻塞或下一步时简要说明。只改详情时也要核对这段摘要。

```text
update_frontmatter(
    path="remefs://auto_memory/codex/abc/OVERVIEW.md",
    key="description",
    value="正在排查 Shell 输出重定向失败。管道测试已通过，重定向问题尚未复现。下一步在空工作区复测并记录路径和权限。",
    expected_version=v
)
```

`v` 取自正文、链接和标签保存后重新读取的 `OVERVIEW.md`。版本冲突时重读合并，再按最新内容概括。摘要和内容都未变化时跳过写入。链接失效或摘要保存失败时，由 Agent 在本次执行中处理。

### 会话交接

`remefs://{auto_memory_dir}/{harness}/{session_id}/OVERVIEW.md`

文件头保留 `harness`、`session_id`、指向原文的 `resource_path` 和[准备阶段](./agent.md#prepare) 维护的 `working_directories` 和 `source_ranges`。即使拆成多份详情，目录列表和各代次的行号区间也留在入口。Agent 不改写这些字段，不把查询得到的 `project_names` 写进文件。`origin_path` 始终指向入口。原文路径、代次、轮次和实际行号跟随相应结论，拆分时一并移入详情。

### 全局偏好和个人信息

预置主题 `global` 直接写入 `remefs://{dream_global_dir}/OVERVIEW.md`。按[默认配置](./config.md#config)，入口为 `remefs://dream_global/OVERVIEW.md`。

```markdown
---
description: 用户日常使用中文，偏好先说结论再按需展开。表格偏好仅观察到一次，仍待确认。
---

# 全局偏好与个人信息

## 长期偏好
解释问题先说结论，再按需展开。用户在 Codex 会话 abc 第 9 轮明确要求。

## 稳定个人信息
日常工作语言为中文。用户在 Claude Code 会话 xyz 第 2 轮说明。

## 观察草稿
对比方案时可能更喜欢表格。仅在一次评审中观察到，暂时不作为通用要求。
```

用户明确确认或长期跨项目观察且反例已核实的偏好才进入正式记录。稳定个人信息以用户明确提供的为准。内容多时分成 `preferences.md`、`profile.md` 和 `drafts.md`，入口分别链接。检索时仍标明哪些观察未确认。用户纠正后同步修正范围，项目特例留在对应项目。

### 项目约定

`remefs://{project_dir}/{project_name}/OVERVIEW.md`。每批只处理一个工作目录，写入前重读项目概览。保留其他工作区的记录，注明验证结果适用的目录。

```markdown
---
description: ReMe 测试报告需列出失败用例。两个失败用例已修复一个，重定向问题仍待复现。
---

# ReMe

## 项目偏好
每次报告测试结果时列出失败用例。依据为 /work/ReMe2 的 Codex 会话 abc 第 9 轮。

## 项目进展
两个失败用例中已修复一个，重定向问题仍待复现。
```

<a id="index-skill"></a>

## 2. index-skill · 标签和链接

用 `p` 表示会话概览路径，`v` 表示最近一次读取或写入返回的版本。

| 步骤 | 调用或写法 | 判断 |
| --- | --- | --- |
| 查已有标签 | `list_tags(path="remefs://auto_memory", order_by="file_count")` | 复用已有词。再读目标文件，确认原有标签，不能用全局统计替代文件内容 |
| 更新标签 | `update_frontmatter(path=p, key="memory_tags", value=["shell","redirection"], expected_version=v)` | 合并去重后写入完整列表。沿用当前默认上限，每个文件 3 个，每个最长 64 字符 |
| 找候选文件 | `search(query="redirection", path="remefs://auto_memory")` | 按关键词查正文，按需附加 `tags` 过滤。关键词要出现在正文，不能只写进文件头 |
| 核对具体字样 | `shell(cmd="grep -rn redirection remefs://auto_memory")` | 在授权范围搜原文，能找到尚未刷新索引的内容。用 `sed -n` 核对上下文 |
| 建立链接 | 在概览正文中写 `[验证记录](./verification.md)` | 只链接核实过、可见范围相容的目标，并写清关联理由。路径重名时避免裸写 `[[OVERVIEW]]` |
| 验证和回查 | `search(tags=["redirection"])`、`traverse(path=p, direction="forward")` | 索引刷新后可按标签定位，再沿正文链接找到详情。反向用 `direction="backward"` |

[update_frontmatter](./tool.md#update-frontmatter) 只改文件头。正文链接在 `python` Job 内先取 `reme.stat(p).version`，确认版本有效后读取 `reme.cat(p).text`，再用 `reme.tee(p, stdin=text, expected_version=v)` 按原版本 `v` 更新。`refresh_indexes` 增量更新，`reconcile_indexes` 校验遗漏。关键词搜正文，标签查文件头，关系图沿 Markdown 链接查找。

<a id="reminder"></a>

## 3. reminder_skill · 是否值得提醒

默认保持安静。按 [reminder_skill](../../reme/builtin/skills/reminder_skill_zh/SKILL.md) 核对 `TASK.md`、用户原话和最新证据。更新偏好草稿、补标签或重复观察到同一情况时，不打扰用户。确需提醒时，按[紧急程度](./inbox.md#reminders)选择立即尝试提醒（P0）、等用户空闲时展示（P1）或定时汇总（P2）。

例如，用户给额外配置的 `release` 主题留了一条要求「发布验证失败，需要我决定时再告诉我」。该任务按下表使用 [manage_reminder](./tool.md#manage-reminder)。

| 发布验证第 42 次运行 | 如何处理 |
| --- | --- |
| 首次失败，系统还在自动重试 | 继续等待，无需用户决定 |
| 重试结束仍有 3 项失败，发布暂停 | 先查历史，尚未提交时用 `add` 提交一条 P1，说明影响并询问是否重跑 |
| 同一失败换了来源或措辞，用户还没回复 | 不重复提醒。只有影响、期限或待决定事项实质变化，或用户指定的再次提醒时间到了，才简短补充 |
| 提交超时或任务重放 | 先查历史，确认未提交且仍需提醒时才用原键 `reme-run-42-failed` 重试 |
| 验证恢复 | 只对自己提交、接收助手尚未处理且未发出的提醒调用 `cancel`，使用查到的 `notice_id` |

提交成功只表示提醒已进入个人收件箱。助手处理、渠道送达与用户已读分别记录。
