<h1 align="center">
  <img src="docs/figure/reme_logo.png" width="50%" alt="ReMe">
</h1>

<p align="center">
  <strong>面向 AI Agent 的本地优先记忆文件系统</strong><br>
  <code>&gt;_</code> 用 Shell 执行命令，<code>&lt;/&gt;</code> 用 Python 写代码。两种方式操作同一份记忆。
</p>

<p align="center">
  <a href="./README.md">English</a> · <a href="#在本地试一试">上手体验</a> · <a href="https://reme.agentscope.io/zh/">文档</a> · <a href="https://pypi.org/project/reme-ai/">PyPI</a> · <a href="#研究">研究</a>
</p>

Agent 可以用熟悉的 Linux 命令从会议笔记里找出待办，再用一段 Python 去重，写成一份交接清单。
应用决定把笔记存在本地目录还是数据库里。Agent 始终使用 `remefs://` 路径，底层换了存储，命令和代码照用。

<img src="docs/figure/reme-filesystem-flow-animated.svg" width="100%" alt="AI Agent 通过 reme_shell 或 reme_python 访问同一个 ReMe 文件系统，底层可选本地文件或数据库。">

## 为什么用文件系统做记忆？

- **Linux 风格的 Shell。** 把 `rg` 的结果通过管道交给 `head`，模型只需看前几行。ReMe 的原生 Rust 引擎流式处理已授权的数据。
  `reme shell` 支持常用 Linux 命令和部分参数，每次调用独立执行。
- **Python CodeAct。** Agent 把多步操作写成一段代码。一次 `reme python` 调用就能读笔记、去重、保存报告，最后只把数量返回给模型。
  代码在 WASI 沙箱中执行，通过预置的 `reme` 对象访问获准读写的文件。
- **Memory as File，记忆写成文件。** 一条决策、一项偏好、一套操作流程，都可以保存在有明确路径的文件里，供下一个 Agent 读取和修改。
  使用默认的本地存储时，你可以直接用编辑器打开同一份 Markdown，用 Git 追踪变化。
- **File as Memory，文件用作记忆。** 已有的 Markdown 笔记放进 `daily/` 或 `digest/` 就能参与检索。
  ReMe 从原文构建 [BM25 关键词索引](https://reme.agentscope.io/zh/memory_search)、[标签索引](https://reme.agentscope.io/zh/blog_20260920)和链接图，三者都能从文件重建。

## 在本地试一试

**两次会议提了三条待办，去重后还剩几项？** 先找到原文，再给下一个 Agent 留一份交接清单。整个示例无需模型或 API 密钥。

准备好独立的 Python 环境和 Rust 工具链。在第一个终端进入[仓库根目录](https://github.com/agentscope-ai/ReMe)，构建引擎并保持服务运行。

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/local
```

本例使用 `file_system`。安装 `reme-ai[core]` 后，直接运行 `reme start` 会监听 Codex 和 Claude Code 会话，并将选中的对话交给配置的模型整理。请先确认[日志目录和模型配置](https://reme.agentscope.io/zh/configuration)。

在第二个终端激活同一环境。用 `reme apply_patch` 一次写入两份会议记录，再用 `reme shell` 查找待办。补丁里的 `Add File` 会覆盖同名文件，请使用空的示例工作区。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: daily/mon.md
+TODO publish docs
*** Add File: daily/tue.md
+TODO publish docs
+TODO run tests
*** End Patch
PATCH

reme shell <<'SH'
notes=remefs://daily
for note in "$notes"/*.md; do
    hits=$(grep -n '^TODO ' "$note" | head -n 5)
    if [ -n "$hits" ]; then
        printf '%s\n%s\n' "$note" "$hits"
    fi
done
SH
```

`<<'SH'` 让 Bash 把脚本原样交给 ReMe。`for` 遍历每天的 Markdown 笔记，`grep -n` 找出行首的 `TODO` 并保留行号，`head` 每份最多取 5 条。`if` 跳过没有待办的文件。两次会议都提到了发布文档。

```text
remefs://daily/mon.md
1:TODO publish docs
remefs://daily/tue.md
1:TODO publish docs
2:TODO run tests
```

接下来用 `reme python` 一次完成去重和写回。脚本重新搜索文件，避免遗漏每份笔记预览之外的待办。写入前检查搜索结果是否被截断。`create_only=True` 只新建文件，已有交接清单会保留。

```bash
reme python <<'PY'
hits = reme.grep("^TODO ", "remefs://daily", glob="*.md")
if hits.truncated:
    raise ValueError("Narrow the search before counting")
tasks = sorted({hit.text.strip() for hit in hits.matches})
reme.tee("remefs://digest/handoff.md", stdin="\n".join(tasks), create_only=True)
print(len(tasks))
PY
```

脚本输出 `2`。下一个 Agent 只需读交接清单，无需重读两份会议记录。

```bash
reme shell cmd="cat remefs://digest/handoff.md"
```

文件里有两行，分别是 `TODO publish docs` 和 `TODO run tests`。
你也可以直接打开本地的 `.reme-shell-demo/local/digest/handoff.md` 查看。

如果本机已有脚本或补丁，可以[用重定向传入文件内容](https://reme.agentscope.io/zh/reference/cli#stdin)，例如 `reme python < script.py` 或 `reme apply_patch < changes.patch`。

## 换存储，命令照用

每个 ReMe 文件系统绑定一个存储后端。Shell 和 Python 都遵守你授予的文件权限。
在 `file_system` 预设中，两者可以读取 `resource/`，读写 `daily/`、`digest/` 和 `project/`。
Shell 不能任意启动宿主机程序，沙箱里的 Python 不能直接访问宿主机文件或网络。

| 存储方式 | 应用如何处理文件 |
| --- | --- |
| 本地文件 | 把 `remefs://digest/handoff.md` 映射到工作区目录下的文件。 |
| 数据库 | 通过同一路径读写数据库里的文件内容。ReMe 内置 SQLite 后端。接入其他数据库时，需要实现并注册[存储适配器](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/storage/base.py)。 |

可以用内置的 SQLite 适配器验证这一点。在第一个终端按 Ctrl+C 停止服务，然后用空工作区重新启动。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/db \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

原样重跑第二个终端里的命令，交接清单就会写进数据库。切换存储不会自动迁移已有文件。
自定义后端能执行哪些操作，取决于适配器的实现和权限配置。

## 接入你的 Agent

让 Codex、Claude Code 等 Agent 在获准使用的终端里运行 [ReMe CLI](https://reme.agentscope.io/zh/reference/cli)。保持上面的服务运行，确保 Agent 能找到 `reme` 命令。可以把[中文 Skill](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/reme_zh/SKILL.md) 交给 Agent，让它按同一套命令访问工作区。

```bash
reme health_check
reme help
reme shell cmd="rg -n 'TODO publish docs' remefs://daily"
```

试着把下面这个任务交给 Agent。

> 用 ReMe CLI 阅读 `remefs://digest/handoff.md`。哪项待办在两次会议里都出现了？请核对会议记录，引用两处原文和行号。

CLI 默认通过 HTTP 连接服务。客户端只支持工具调用时，可选用 [MCP](https://reme.agentscope.io/zh/services#mcp)。

[CLI 参考](https://reme.agentscope.io/zh/reference/cli) · [Job 参考](https://reme.agentscope.io/zh/reference/jobs) · [`reme/builtin/config/default.yaml`](https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/config/default.yaml)

## 研究

| 论文 | 研究问题 |
| --- | --- |
| [ReMe · Findings of ACL](https://aclanthology.org/2026.findings-acl.829/) | Agent 怎样把过去的经验整理成可以复用和改进的操作步骤？ |
| [ExpG](https://arxiv.org/abs/2608.03403) | 以前调用工具时积累的哪些经验，能帮助 Agent 选择下一步操作？[实验](https://reme.agentscope.io/zh/benchmarks/toolmemory) |
| [HoMe](https://arxiv.org/abs/2611.34624) | 怎样利用评测中的失败案例改进记忆系统？[方法与结果](https://reme.agentscope.io/zh/blog_20261124) |

评测报告涵盖 [LongMemEval](https://reme.agentscope.io/zh/benchmarks/longmemeval)、[BEAM](https://reme.agentscope.io/zh/benchmarks/beam)、[MemLens](https://reme.agentscope.io/zh/benchmarks/memlens)、[MobileMem](https://reme.agentscope.io/zh/benchmarks/mobilemem) 和 [π-Bench](https://reme.agentscope.io/zh/benchmarks/pibench)。

<details>
<summary>引用 ReMe 软件</summary>

```bibtex
@software{ReMe2026,
  title = {Remember me, Refine me: Memory Management Kit for Agents},
  author = {{ReMe Team}},
  url = {https://reme.agentscope.io},
  year = {2026}
}
```

</details>

---

[贡献指南](https://reme.agentscope.io/zh/contributing) · [反馈问题](https://github.com/agentscope-ai/ReMe/issues) · <a href="./LICENSE">Apache 2.0</a>
