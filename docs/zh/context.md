# 跨会话查询项目上下文

一个项目有两个检出目录时，可以把它们映射到同一个项目。先完成[模型与输入配置](./configuration.md)，再将下列内容保存为 `mailer.yaml`。示例目录要换成来源机器会话日志里的绝对工作目录。

```yaml
extends: default
components:
  context_agent:
    auto-project:
      projects:
        mailer: [/work/mailer, /work/mailer-review]
        admin: [/work/mailer/admin]
```

停止已有服务，运行 `reme start config=mailer.yaml workspace_dir=.reme-shell-demo/context`。先查询项目映射，再在已授权的日志目录中产生一次新会话。等采集和整理完成后查询概览。

```bash
reme list_projects
reme list_context type=project project_name=mailer
reme list_context type=session project_name=mailer harness=codex limit=5
reme list_context type=global
```

匹配时优先选择最深的已配置祖先目录。在 `/work/mailer/src` 中的会话归入 `mailer`，在 `/work/mailer/admin/src` 中的会话归入 `admin`。会话查询结果中，工作目录未知时省略 `working_directories`，没有匹配项目时省略 `project_names`。

从所选项目的概览查看构建命令，从全局概览查看回复语言等通用偏好。`project_name` 只对本次 `list_context` 调用生效。要在 mailer 的笔记中查找构建说明，可以运行 `reme search query=build path=remefs://project/mailer`。

项目已列出但没有概览时，检查日志中的工作路径、[采集起点](./connector.md)、Agent 状态和索引刷新。只有手写笔记时，请直接用 `reme search`。

## 怎样读一次查询结果

1. 先读 `session.items` 中的 `description`。若 `origin_path` 为空，会话活动可能已被记录，概览仍待整理。
2. 用返回的 `origin_path` 打开对应文件。项目概览会说明团队决策，会话概览保留更具体的调查步骤。
3. 如果清单很长，可用下面的命令先统计各来源的会话数量，再按项目查看。下一页传 `page=2`。

```bash
reme list_context type=session group_by=harness
reme list_context type=session project_name=mailer limit=5
```

## 如何核实概览里的结论

先从项目概览中找决定，再从会话概览找证据。引用保存的会话片段时，按返回的命令和版本信息读取，避免原始日志被替换后误引。若没有授权访问某条证据，应说明无法核实。
