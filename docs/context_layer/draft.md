

1. REME: better context layer
- 更低的成本
- 管理用户的context
- memory as files
- event driven
- watch cc codex
- screenshot
- realtime

context agent

过滤无效信息 提取重要信息
对话式升级 集中式的管理
非对话式的上下文被集中管理

2. 应用场景是proactive
- always on

3. Remy是POC demo


manage-notebook skill 搭配 manage_notebook 保存是 project/{name}/ todo.jsonl
proactive-record 拆分逻辑 record_memory + proactive
record_memory

proactive skill 就是提醒 提醒之前先看之前的提醒内容 get_recent_proactive_message




read_inbox_once




重新梳理proactive runtime故事 现在股市变成 context layer了 原来reme4的逻辑是memory layer
原来的proactive runtime 改名叫 context agent；逻辑是构建跨平台的中心化的上下文层 提供proactive 的能力 主动提醒用户
这样来讲述故事
context agent 包括 auto_memory 这些 另一类是chat agent 这个是不变的


record memory skill
1. read_inbox_once 读进来事件内容和path 要求并求读完全部内容 一定只读一次 收件箱给准备好
2. read_task 获取用户需求
3. 提炼关键信息 && 检索历史信息 注意这里只检索daily 目录下 而不是工作区 rg需要agent自己约束 search_workspace可以通过代码约束
    - rg 正则or关键字，最多3次
    - search_workspace bm25 && embedding检索（可选）
    - read_recent_memory 默认返回 最近10条 为了不要记录重复信息
4. 记录 {record_path}
   结合当前事件 和 历史关键词搜索到的 包括recent看到的，记录 {record_path}，不要记录重复信息 和用户不需要的信息 要求简洁 md格式 大白话.
   可以结合这些记录和本轮事实做合理、有价值的推理，帮助理解事情的进展、判断可能的影响，或决定下一步怎么做。

consolidate memory skill
整理更新{personal}记忆，删除无用/久远的记忆 保留最新的有用的记忆
1. read_inbox_once 读进来事件内容和path 要求并求读完全部内容
2. read_task 获取用户需求
3. 提炼关键信息 && 检索历史信息 注意这里只检索xxxx目录下 而不是工作区 rg需要agent自己约束 search_workspace可以通过代码约束
   - list_memory 获取xxxx目录下的 name 和desc
   - rg 正则or关键字，最多3次
   - search_workspace bm25 && embedding检索（可选）
4. 更新 包括新增、删除等操作
   - 删除无用信息
   - 哪些主题要更新 确保这里是提炼值得保留的信息
   - 新增要谨慎
   - 可以进行记忆合并

hands up skill
manage_reminder()
支持read 默认是返回最近10个 返回id offset limit
add_reminder(priority，messages)
要求看默认10个 和最近10个不重复提醒 一句话 大白话 简洁
id是 uuid4 hex 6位

保存在 reme_agent_dir/{name}/reminder/messages.jsonl status.jsonl(标记是否读了) 标记id的状态 比如是否读了

manage todo skill
action             参数                              规则
list_project       无                                              返回项目列表
list               project、status、query、order、offset、limit    不筛选则查全部，含已关闭；order=due|created，默认 due；offset=0，limit=100，最大 100
create             text、project、status、due_date                 正文非空；默认项目 default、状态 pending；日期格式 YYYY-MM-DD
get                id                                              返回完整 Todo 和全部进展
update             id、text、project、status、due_date             至少修改一项；未传保留；due_date="" 清除期限；正文非空
update_progress    id、text、progress_id                           不传 progress_id 则追加；传则修改；传且 text="" 则删除；时间自动生成，修改保留原时间
通用规则           id、progress_id、status                         ID 自动生成：uuid4().hex[:6]，冲突重试；状态为 pending、in_progress、closed；关闭与重开通过 update 完成

manage_next_wakeup skill

manage_next_wakeup
action update sleep_time=xxx
action finish

manage_connector skill
list 支持 name 过滤 output_dict 多个item
create sse url
update name output key=value

manage_context_agent
0. 调整预设 list
    auto-research 调整 topic的数量 []
    auto-project 调整 name->list[path] {}
1. 有sse manage_connector + create
2. 定时任务：record memory skill + hands up skill
3. 一次性任务 可能会自己决策是否继续：OVERVIEW.md + consolidate memory skill + hands up skill



auto-memory
record memory skill + hands up skill

auto-dream
consolidate memory skill + hands up skill

auto-project
OVERVIEW.md + consolidate memory skill + manage todo skill + hands up skill

anto-research 增加web search的工具 财联社
OVERVIEW.md + consolidate memory skill + hands up skill

新建 anto-research
OVERVIEW.md + consolidate memory skill + hands up skill

新建任务



reme send_inbox
reme read_inbox
reme send_reminder

reme auto_memory、auto-dream、anto-research

reme manage_connector
reme manage_context_agent


context agent event
context agent cron 一次性提醒 或者 定时任务