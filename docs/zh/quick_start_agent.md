# 接入你的 Agent

推荐用 **Skill + CLI** 接入。保持 ReMe 服务运行，给你的 Agent 客户端（Harness）安装 [`reme-cli` Skill](#skill)。Agent 就能通过 Bash 等终端工具运行 `reme` 命令，读写笔记、查询上下文。

先让 Agent 保存一条项目约定，再开一个新会话读回原文。空工作区就能完成这次验证。Agent 使用自己的模型，无需给 ReMe 配置模型或授权读取会话日志。

## 1. 终端一 · 安装并启动 ReMe {#connect}

服务已经在运行就直接进入[第 2 步](#cli)。第一次用 ReMe，先按[安装与启动](./installation.md#install)装好，再在终端一运行下面的命令。

```bash
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

保持终端一运行。这里沿用[体验记忆](./quick_start.md)的本地工作区。如果之前选了其他存储后端，重启时沿用[原来的启动命令](./installation.md#start)。

## 2. 终端二 · 手动验证 CLI {#cli}

打开第二个终端，激活同一个 Python 环境。使用 Codex CLI 或 Claude Code 时，先进入项目根目录。使用 QwenPaw 时，请在运行 QwenPaw 的环境中检查以下命令。

```bash
command -v reme
reme health_check
```

第一条应打印 `reme` 的可执行文件路径，第二条应返回 **`healthy`**。如果没有看到这两个结果，先[排查连接](#troubleshooting)。

## 3. 给 Harness 安装 `reme-cli` Skill {#skill}

三个客户端使用[同一份中文 `SKILL.md`](https://reme.agentscope.io/zh/prompts/skills#skill/reme-cli/source)。选择表格下方对应的标签页，在终端二运行安装命令。

| Harness（官方安装说明） | 如何安装 `reme-cli` |
| --- | --- |
| [Codex CLI](https://developers.openai.com/codex/skills/) | 保存到项目根目录下的 `.agents/skills/reme-cli/SKILL.md` |
| [Claude Code](https://code.claude.com/docs/zh-CN/skills) | 保存到项目根目录下的 `.claude/skills/reme-cli/SKILL.md` |
| [QwenPaw](https://qwenpaw.agentscope.io/docs/skills/?lang=zh) | 用 `qwenpaw skills install` 在目标 Agent 的工作区安装并启用 |

::: code-group

```bash [Codex CLI]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.agents/skills/reme-cli
mkdir -p "$dest"
if [ ! -e "$dest/SKILL.md" ]; then
  cp -n "$pkg/builtin/skills/reme-cli_zh/SKILL.md" "$dest/SKILL.md"
fi
head -n 4 "$dest/SKILL.md"
```

```bash [Claude Code]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.claude/skills/reme-cli
mkdir -p "$dest"
if [ ! -e "$dest/SKILL.md" ]; then
  cp -n "$pkg/builtin/skills/reme-cli_zh/SKILL.md" "$dest/SKILL.md"
fi
head -n 4 "$dest/SKILL.md"
```

```bash [QwenPaw]
agent_id=default  # 使用其他 Agent 时，换成它的 ID
pkg=$(python -c 'import reme; print(reme.__path__[0])')
qwenpaw skills install "$pkg/builtin/skills/reme-cli_zh" --agent-id "$agent_id"
qwenpaw skills list --agent-id "$agent_id" --status enabled
```

:::

使用 Codex CLI 或 Claude Code 时，检查输出的文件头是否包含 `name: reme-cli` 和 `description`。使用 QwenPaw 时，确认已启用的技能列表中有 `reme-cli`。

其他支持 Skill 和终端命令的 Harness 也可以使用这份文件。手动复制时，请保留开头的名称和描述。

## 4. 开两次对话，看看助手能不能读回笔记 {#verify}

运行 `codex` 后输入 `$` 选择 `reme-cli`，或运行 `claude` 后输入 `/reme-cli`。使用 QwenPaw 时，在控制台选择刚刚安装了 Skill 的 Agent，新开对话。

先让 Agent 使用 `reme-cli` 在终端执行 `reme health_check`。看到 `healthy` 后，再试着写入和读取笔记。

### 第一次对话 · 写入约定

> 请用 ReMe 记住这条项目约定：“每次发布前都要在预览环境试发一封邮件。”保存到 `remefs://project/mailer/release.md`。如果文件已存在，请先停下来告诉我。写完后读回原文，告诉我实际执行了哪些命令。

查看助手的工具调用记录，确认它运行了 `reme` 命令，写入和读回都成功。如果文件已存在，可以给两次对话换一个相同的新文件名。

### 新会话 · 读回原文

保持 ReMe 服务运行，用同一个 Agent 新开会话。这次只给路径。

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
| 助手找不到 `reme-cli` | 检查项目里的 `SKILL.md` 路径。使用 QwenPaw 时，确认当前 Agent 已启用该 Skill。再开一个新会话。 |
| 你的终端能运行，助手却找不到 `reme` | 让助手执行 `command -v reme`，检查它是否继承了正确的 Python 环境。 |
| 命令存在，但连接失败 | 确认客户端可以访问服务地址。使用自定义端口时，告诉助手每条命令都带上实际端口，例如 `port=2444`。 |
| 服务正常，却找不到笔记 | 核对服务启动目录、`workspace_dir` 和读取权限。使用容器或远程终端时，`127.0.0.1` 指向客户端所在的环境。 |

## 换一个客户端怎么接？

- 能在终端里跑命令，就用 [CLI](./integration.md)。先让助手运行 `reme health_check`，确认它和你连到同一个服务。
- 客户端设置里有「添加 MCP 服务」，按 [MCP 接入](./mcp.md)填写地址，再让助手列出可用工具。
- 想从自己的应用里查询摘要，照 [HTTP 示例](./http_api.md)发请求，检查返回的 `success` 和 `answer`。

换入口时可以继续用原工作区。需要令牌时，看[客户端该把令牌放在哪里](./runtime.md#token)。
