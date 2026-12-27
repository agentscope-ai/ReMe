# 接入你的 Agent

推荐用 **Skill + CLI** 接入。保持 ReMe 服务运行，给你的 Agent 客户端（Harness）安装 [`reme-cli` Skill](#skill)。Agent 就能通过 Bash 等终端工具运行 `reme` 命令，读写笔记、查询上下文。

先让 Agent 保存一条项目约定，再开一个新会话读回原文。空工作区就能完成这次验证。Agent 使用自己的模型，无需给 ReMe 配置模型或授权读取会话日志。

## 1. 终端一 · 安装并启动 ReMe {#connect}

服务已在运行时，直接[验证 CLI](#cli)。首次启动请在 Linux 或 macOS 上使用 Python 3.11+。在终端一运行以下命令并保持服务运行。

```bash
pip install "reme-ai[core,python]>=0.5"
reme start config=file_system
```

要继续使用[体验记忆](./quick_start.md)中的笔记，请在原目录启动。其他存储后端见[启动示例](./installation.md#storage)。

## 2. 终端二 · 验证 CLI {#cli}

使用 Codex CLI 或 Claude Code 时，进入目标项目的根目录。

```bash
command -v reme
reme health_check
```

记下 `reme` 的绝对路径。健康检查应返回 `"ready": true`，否则先[检查连接](#troubleshooting)。

## 3. 给助手安装 `reme-cli` Skill {#skill}

三个客户端使用[同一份中文 Skill](https://reme.agentscope.io/zh/prompts/skills#skill/reme-cli/source)。在终端二选择对应的标签页。要让两个客户端接力，请分别安装。

::: details QwenPaw 和 ReMe 在不同的 Python 环境里？
保留 QwenPaw 自己的依赖。下面的 `python` 用来定位 **ReMe 5** 的 Skill，因此在 ReMe 环境里执行。如果找不到 `qwenpaw`，把两处 `qwenpaw` 换成其所在环境的可执行文件绝对路径。将 `default` 换成目标 Agent 的 ID。让 Agent 使用第 2 步得到的 `reme` 绝对路径，确认它能从自己的终端连上同一个服务。
:::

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
cmp "$dest/SKILL.md" "$pkg/builtin/skills/reme-cli_zh/SKILL.md" && head -n 4 "$dest/SKILL.md"
```

```bash [Claude Code]
pkg=$(python -c 'import reme; print(reme.__path__[0])')
dest=.claude/skills/reme-cli
mkdir -p "$dest"
if [ ! -e "$dest/SKILL.md" ]; then
  cp -n "$pkg/builtin/skills/reme-cli_zh/SKILL.md" "$dest/SKILL.md"
fi
cmp "$dest/SKILL.md" "$pkg/builtin/skills/reme-cli_zh/SKILL.md" && head -n 4 "$dest/SKILL.md"
```

```bash [QwenPaw]
agent_id=default
pkg=$(python -c 'import reme; print(reme.__path__[0])')
qwenpaw skills install "$pkg/builtin/skills/reme-cli_zh" --agent-id "$agent_id"
qwenpaw skills list --agent-id "$agent_id" --status enabled
```

:::

Codex CLI 和 Claude Code 的脚本只创建缺少的文件。`cmp` 确认安装内容与当前软件包一致后，会显示包含 `name: reme-cli` 和 `description` 的文件头。若提示文件不同，请先比较差异，保留自己的修改，再更新项目中的 `SKILL.md`。QwenPaw 用户请确认已启用列表里出现了 `reme-cli`。

## 4. 开两次对话，看看助手能不能读回笔记 {#verify}

运行 `codex` 后输入 `$` 选择 `reme-cli`，或运行 `claude` 后输入 `/reme-cli`。使用 QwenPaw 时，在控制台选择刚刚安装了 Skill 的 Agent，新开对话。

先让 Agent 使用 `reme-cli` 在终端执行 `reme health_check`。看到 `"ready": true` 后，再试着写入和读取笔记。

### 第一次对话 · 写入约定

> 请用 ReMe 记住这条项目约定：“每次发布前都要在预览环境试发一封邮件。”保存到 `remefs://project/mailer/release.md`。如果文件已存在，请先停下来告诉我。写完后读回原文，告诉我实际执行了哪些命令。

查看助手的工具调用记录，确认它运行了 `reme` 命令，写入和读回都成功。如果文件已存在，可以给两次对话换一个相同的新文件名。

### 新会话 · 读回原文

保持 ReMe 服务运行，用同一个 Agent 新开会话。这次只给路径。

> 请用 ReMe 读取 `remefs://project/mailer/release.md`。这个项目发布前要做什么？请引用原文并列出来源路径。找不到就告诉我，不要猜。

**验证成功**时，你能看到助手实际调用 `reme` 读取笔记，并引用“每次发布前都要在预览环境试发一封邮件。”来源路径应与第一次写入的一致。

你也可以在终端二直接核对助手保存的原文。

```bash
reme shell cmd="cat remefs://project/mailer/release.md"
```

## 换个客户端，接着排查邮件问题 {#handoff}

如果只做过 [README 练习](../../README_ZH.md)，请先[查回会话待办](./context.md#examples)。下面的交接需要完成[体验记忆](./quick_start.md#summary)，把团队决定存入项目摘要。

假设之前用 Codex 排查邮件问题，现在改用 Claude Code 接手。保持同一服务运行，在另一个客户端里[安装 Skill](#skill)，新开会话问它下面的问题。只用一个客户端时，直接开新会话也可以。

> 请用 ReMe 查看 mailer 项目的摘要。现在应该把重试次数加到三次吗？沿摘要中的链接核对依据，引用原文和文件路径。哪些事还没验证？请保持文件不变。

检查工具记录，确认助手运行了 `reme list_context type=project project_name=mailer`，再读了 `remefs://project/mailer/tue.md`。它应该能说清楚，服务端在超时前已经收到了邮件，目前保留一次重试，复用消息 ID 的去重效果还没验证。

要让 ReMe 自动整理新对话，继续看[体验上下文](./quick_start_context.md)。

## 接入遇到问题？ {#troubleshooting}

| 现象 | 先检查什么 |
| --- | --- |
| 助手找不到 `reme-cli` | 检查项目里的 `SKILL.md` 路径。使用 QwenPaw 时，确认当前 Agent 已启用该 Skill。再开一个新会话。 |
| 你的终端能运行，助手却找不到 `reme` | 让助手执行 `command -v reme`，检查它是否继承了正确的 Python 环境。 |
| 命令存在，但连接失败 | 确认客户端可以访问服务地址。使用自定义端口时，告诉助手每条命令都带上实际端口，例如 `--url http://127.0.0.1:2444`。 |
| 服务正常，却找不到笔记 | 核对服务启动目录、`workspace.root` 和读取权限。使用容器或远程终端时，`127.0.0.1` 指向客户端所在的环境。 |

## 换一个客户端怎么接？

- 能在终端里跑命令，就用 [CLI](./integration.md)。先让助手运行 `reme health_check`，确认它和你连到同一个服务。
- 客户端设置里有「添加 MCP 服务」，按 [MCP 接入](./mcp.md)填写地址，再让助手列出可用工具。
- 想从自己的应用里查询摘要，照 [HTTP 示例](./http_api.md)发请求，检查返回的 `success` 和 `answer`。

换入口时可以继续用原工作区。需要令牌时，看[客户端该把令牌放在哪里](./runtime.md#token)。
