# 主动智能运行总览

更新日期：2026-11-30。Web、桌面和移动端共用 Studio React 界面；后端契约以公共模型为准。

## 界面与交互

主动智能默认展示三层流程总览。左侧保留总览入口，并分为默认折叠的「数据源」和默认展开的「Proactive Runtime」。
进入详情时，侧栏自动展开并选中对应项目。

```text
数据源（单行，横向滚动）
    ↓ 按实际订阅关系连接
Proactive Runtime（单行，横向滚动）
    每个 Runtime：收件箱 → Agent → 发件箱
    ↓
Remy 收件箱 → Remy 判断与处理 → 提醒
```

来源与 Runtime 始终各占一行，超出宽度独立横向滚动。连线随滚动、缩放和侧栏调整重新对齐，
仅显示可见端口之间的连接。暂停保留订阅关系，取消订阅才移除对应连线。
总览只显示名称、状态、队列数量和连接方向；悬停或键盘聚焦突出相关连接。

| 点击对象 | 目标页面 | 管理与内容边界 |
| --- | --- | --- |
| 数据源 | 来源详情 | 开启／暂停、名称、接收 Runtime；查看最近入队事件及原始文件 |
| Runtime 标题或 Agent | 任务进展 | 复用现有任务页面；侧栏提供 TASK.md、收件箱、发件箱和设置 |
| Runtime 收件箱／发件箱 | 对应任务栏目 | 保留现有筛选、分页与详情行为 |
| Remy 收件箱 | Remy 收件箱列表 | 复用原接口和处理状态 |
| 提醒 | 提醒列表 | 复用完整消息、来源引用和已读行为 |

连接关系在来源详情页选择接收 Runtime 后保存，总览不提供拖拽或配置抽屉。
来源开启／暂停与 Runtime 开关独立。来源表单有未保存修改时阻止误跳转，支持保存或放弃修改。

卡片逐层入场，执行中的 Agent 有环绕动画。实际入队、领取、准备投递、确认送达和生成提醒时，
只在对应连接播放光点；首次加载、重连、页面恢复不重播历史动作。断线保留最后状态并停止活动动画；
页面不可见或系统偏好减少动态效果时不播放流转动画。

数据源统一按类型显示默认图标。
来源改名不改变身份；历史事件保留入队时的来源快照。

## 后端接口与归属

只新增 `watch_proactive_overview` 一个公开 StreamJob，其他能力复用现有入口。

| 入口 | 当前能力 | 数据归属 |
| --- | --- | --- |
| `watch_proactive_overview` | 来源、任务状态、最近输入、Remy 收件箱、提醒、工作区；快照、增量、心跳和短暂动作 | 只读组合各组件，不调用模型、不创建会话、不消费输入 |
| `manage_connector` | `list/create/update/send`；预设与 SSE 来源统一目录及 source_id | ConnectorManager；采集控制与订阅定义仍保存在各自文件 |
| `manage_proactive_runtime` | 创建及设置 event/time 任务；计划自动形成 time 来源 | 原 Runtime 及任务文件；投递使用现有自动恢复 |
| `list_agent_inbox` | 状态筛选、单任务分页、真实入队时间、来源和执行关联 | Inbox 锁内统一投影 |
| `list_task_reminders` / `read_agent_reminder` | 完整正文、投递和接收状态、原生消息及完整来源追踪 | 发送方 Outbox、接收方 Inbox、原生会话 |
| 文件接口 | 原相对路径、正文读取和编辑 | 原权限、大小限制及版本检查 |

预设来源为 `preset:<job-name>`，自定义订阅为 `source_<uuid>`。时间来源为 `time:<agent-name>`。
按 Cron 采集的屏幕、对话和行情仍以 event 输入；仅 Runtime 自身计划产生 time 输入。

`manage_connector` 参数：

| action | 参数与行为 |
| --- | --- |
| `list` | 返回统一 `items/total` |
| `create` | `name`、非空 `runtime_names`、`binding.url`；固定 SSE/CloudEvents |
| `update` | `source_id`，以及 `name/runtime_names/enabled` 的非空子集；缺省不修改，显式 null 拒绝 |
| `send` | `runtime_names` 和非空 `events`，按接收方分别返回成功、拒绝和错误 |

`runtime_names` 完整替换；空数组继续采集但不投递新批次。`enabled` 只控制来源，与任务开关独立。
保存的批次冻结目标、事件及来源，改名、改目标和重启不改变重试内容。
状态区分配置开关、Job 可用性、连接、采集时间、入队时间和投递积压；损坏状态隔离到对应来源。
只保留当前参数与入箱存储格式，不保留 enable/pause、connector_job 请求别名或未封装的 Inbox 读取分支。
实现不自动迁移或删除用户工作区内容。

## 执行事实与状态

Inbox 持久化事件、真实 received_at 和来源快照；幂等重试保持首次入队时间。
一条输入可以进入多个任务，以 `(agent_name, event_id)` 区分。每轮领取批次拥有独立 run_id，
关联全部 event_ids、source_refs、原生会话/turn、阶段和已确认 record_paths。
提交回执保留有产物但无需提醒的轮次；恢复从这些文件重建视图。

| 字段或事实 | 含义 |
| --- | --- |
| `event_ts` | 来源事件发生时间 |
| `received_at` | 接收方首次成功持久入队的时间 |
| `waiting_count / processing_count` | 互不重叠；原 pending_count 仍包含两者 |
| `started_at / completed_at` | 当前执行尝试的起止时间 |
| `waiting_reason / waiting_until` | 与调度器共用判断：暂停、等输入、等计划、冷却、退避、执行等待或停止 |
| `retry_at / next_trigger_at` | 执行重试时间与计划时间分别表示 |
| notification `delivered` | 已进入目标 Inbox；不代表 Remy 已处理或用户已读 |
| 提醒 `created_at / delivered_at` | 创建和确认投递分开；未确认时 delivered_at 为空 |
| `remy_processing / read_at` | 接收方处理状态与用户阅读状态分别表示 |

## 订阅与动效

连接首先返回 `snapshot`。后续 `update` 带 epoch、revision、previous_revision、实体替换/删除及 transitions；
空闲返回 heartbeat，沿用 StreamChunk error/done。版本不连续或慢读者超过缓冲范围时重新取快照。
共享投影最多八组，内部变更及时刷新，外部文件修改约五秒校验一次；投影和动作日志均可丢弃重建。

| 已确认事实 | 界面反馈 |
| --- | --- |
| 首次持久入队 | 来源 → 事件收件箱流动一次 |
| 成功领取批次 | 收件箱 → Runtime 流动一次 |
| 通知进入 Remy Inbox | Runtime → Remy 收件箱流动一次 |
| 提醒写入原生会话 | Remy 收件箱 → 提醒流动一次 |

两端共享同一个按真实标记位置绘制的轨道；折叠、缩放和卡片尺寸变化会重新测量。
事件采用蓝色实线，时间采用紫色虚线，使用短拖尾、柔和光晕和一次性接收高亮。
业务动作只随已确认事件播放；另有每五秒一次的灰色虚线示意，并明确标注“示意动画”，不改变计数或运行状态。
运行中的任务可轻微呼吸，失败保留原因和自动恢复状态。
工具名称不能作为文件读取证据。
首次快照、重连、重新进入页面、后台恢复及重新打开动画均不重播历史动作。
隐藏页面、减少动态效果偏好或高流量时省略动画，计数与状态照常更新。离线保留最后快照并标注更新时间。

总览仅保留最近窗口；完整历史通过已有单任务分页查询。打开的详情移出窗口后仍保留当前条目。
Remy 的 P0/P1/P2 数量统计全部待处理提醒，不计入正在处理的批次；旧后端缺少这项统计时显示未知，保留其他总览内容。
工作区只保留配置入口、最近投递记录、当前/最近执行产物及最近列表引用；窗口移出不会删除原文件。

## 实现入口

- [总览公共模型](../../reme/schema/proactive_overview.py)、[来源模型](../../reme/schema/proactive_connector.py)
- [总览订阅](../../reme/steps/proactive/overview.py)、[总览共享状态](../../reme/utils/proactive_overview.py)
- [来源管理](../../reme/components/proactive/connector/manager.py)、[Inbox](../../reme/components/proactive/inbox/base.py)
- [共享客户端](../../reme_studio/client/src/proactive-overview.ts)、[共享界面](../../reme_studio/workbench/src/proactive/index.tsx)

独立 HTML 模拟原型已由正式共享界面替代。验证使用隔离工作区和真实队列、投递组件；模型边界使用测试替身。
