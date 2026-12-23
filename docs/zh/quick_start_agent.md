# 接入你的 Agent

让 Codex 或 Claude Code 记下一条项目约定，再开一个新会话，请它从 ReMe 读回原文。空工作区就能完成这次验证。

这里用 **Skill + CLI**。Skill 是一份给助手看的操作说明，告诉它怎样在终端里用 `reme` 命令写笔记、读笔记。

这次用的是助手自己的模型。ReMe 只负责保存和读取笔记，不用给它配模型，也不用让它读取聊天记录。

## 1. 终端一 · 安装并启动 ReMe {#connect}

服务已经在运行就直接进入[第 2 步](#cli)。第一次用 ReMe，先按[安装与启动](./installation.md#install)装好，再在终端一运行下面的命令。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

保持终端一运行。这里沿用[体验记忆](./quick_start.md)的本地工作区。如果之前选了其他存储后端，重启时沿用[原来的启动命令](./installation.md#start)。

## 2. 终端二 · 手动验证 CLI {#cli}

打开第二个终端，激活同一个 Python 环境，进入准备让助手打开的项目根目录。先自己运行一次检查。

```bash
command -v reme
reme health_check
```

第一条应打印 `reme` 的可执行文件路径，第二条应返回 **`healthy`**。如果没有看到这两个结果，先[排查连接](#troubleshooting)。接下来的安装和启动助手都在终端二完成。

## 3. 给你的助手安装 Skill {#skill}

选择你使用的客户端。下面的命令从当前 ReMe 安装包里复制中文 `SKILL.md`，安装范围是当前项目。`cp -n` 会保留已有文件。

::: code-group

```bash [Codex]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.agents/skills/reme-cli
mkdir -p "$dest"
cp -n "$pkg/builtin/skills/reme-cli_zh/SKILL.md" "$dest/SKILL.md"
head -n 4 "$dest/SKILL.md"
```

```bash [Claude Code]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.claude/skills/reme-cli
mkdir -p "$dest"
cp -n "$pkg/builtin/skills/reme-cli_zh/SKILL.md" "$dest/SKILL.md"
head -n 4 "$dest/SKILL.md"
```

:::

确认输出中包含 `name: reme-cli` 和 `description`。项目目录里只需放操作说明，笔记由 ReMe 服务保存。

| 客户端（Harness） | 项目内的 Skill 目录 | 在终端二启动 | 在对话框中调用 |
| --- | --- | --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | `.agents/skills/reme-cli/` | `codex` | 输入 `$` 选择 `reme-cli`，或用 `/skills` 查找 |
| [Claude Code](https://code.claude.com/docs/en/skills) | `.claude/skills/reme-cli/` | `claude` | 输入 `/reme-cli`，后面接上任务 |

其他支持 Skill 和终端命令的 Harness 也可以使用[同一份 Skill](https://reme.agentscope.io/zh/prompts/skills#skill/reme-cli/source)。将完整内容保存为客户端要求的 `SKILL.md`，保留开头的名称和描述。

## 4. 开两次对话，看看助手能不能读回笔记 {#verify}

在项目根目录启动已安装的客户端。按上表选中 Skill，把下面的话发给助手。

### 第一次对话 · 写入约定

> 请用 ReMe 记住这条项目约定：“每次发布前都要在预览环境试发一封邮件。”保存到 `remefs://project/mailer/release.md`。如果文件已存在，请先停下来告诉我。写完后读回原文，告诉我实际执行了哪些命令。

查看助手的工具调用记录，确认它运行了 `reme` 命令，写入和读回都成功。如果文件已存在，可以给两次对话换一个相同的新文件名。

### 新会话 · 读回原文

保持 ReMe 服务运行，在同一个项目中新开会话。再次选中 Skill，这次只给路径。

> 请用 ReMe 读取 `remefs://project/mailer/release.md`。这个项目发布前要做什么？请引用原文并列出来源路径。找不到就告诉我，不要猜。

**验证成功**时，你能看到助手实际调用 `reme` 读取笔记，并引用“每次发布前都要在预览环境试发一封邮件。”来源路径应与第一次写入的一致。

想让助手也能查到自动整理的会话摘要？按[体验上下文](./quick_start_context.md)启动服务后，沿用已安装的 Skill，让助手执行 `reme list_context type=session limit=3`。

::: details 已完成「体验记忆」？再试一次跨文件查询
> 请用 ReMe 检查 `remefs://project/mailer/` 下的 `mon.md` 和 `tue.md`。哪项待办出现了两次？列出原文、文件名和行号，保留原文件不变。

两份笔记的第 2 行都是 `TODO trace message 42`。
:::

## 接入遇到问题？ {#troubleshooting}

| 现象 | 先检查什么 |
| --- | --- |
| 助手找不到 `reme-cli` | 检查项目根目录、技能目录和 `SKILL.md` 的文件名，再从该项目打开新会话。 |
| 你的终端能运行，助手却找不到 `reme` | 让助手执行 `command -v reme`，检查它是否继承了正确的 Python 环境。 |
| 命令存在，但连接失败 | 确认客户端可以访问服务地址。使用自定义端口时，告诉助手每条命令都带上实际端口，例如 `port=2444`。 |
| 服务正常，却找不到笔记 | 核对服务启动目录、`workspace_dir` 和读取权限。使用容器或远程终端时，`127.0.0.1` 指向客户端所在的环境。 |

## 换一个客户端怎么接？

- 能在终端里跑命令，就用 [CLI](./integration.md)。先让助手运行 `reme health_check`，确认它和你连到同一个服务。
- 客户端设置里有「添加 MCP 服务」，按 [MCP 接入](./mcp.md)填写地址，再让助手列出可用工具。
- 想从自己的应用里查询摘要，照 [HTTP 示例](./http_api.md)发请求，检查返回的 `success` 和 `answer`。

换入口时可以继续用原工作区。需要令牌时，看[客户端该把令牌放在哪里](./runtime.md#token)。
