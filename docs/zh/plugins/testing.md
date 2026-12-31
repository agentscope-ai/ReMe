# 插件测试与打包

用 Auto Finance 检查三件事，源码和已安装的插件是否一致、重复事件如何处理、安装包能否独立运行。测试使用模拟输入，无需模型密钥。

## 1. 先确认装的是哪一份 {#source}

按[第一个插件](./index.md#install)完成安装，在仓库根目录运行。

```bash
python -m pip show reme-auto-finance
reme config check config=default 'plugins=["auto-finance"]'
```

对照[发现的插件入口](./index.md#verify)核对安装位置。配置检查会加载插件，但不会启动定时任务。

## 2. 故意让同一条消息来两遍 {#tests}

先测同一条快讯的重复投递和正文更正，再跑完整套件。

```bash
python -m pytest plugins/auto-finance/tests -q -k same_source_revision
python -m pytest plugins/auto-finance/tests -q --tb=short
```

第一条应显示 `1 passed`。参照[插件测试](../../../plugins/auto-finance/tests/test_auto_finance.py)隔离工作区、固定时间，模拟外部请求和模型，保留 Job 和收件箱。

| 给插件什么输入 | 检查什么结果 |
| --- | --- |
| 同一条消息重复出现，后来正文有更正 | 原版本只处理一次，更正的内容还能读到 |
| 没有新消息，行情也没有更新 | 跳过模型调用，原来的笔记保持不变 |
| 一个来源超时，另一个正常 | 正常来源继续处理，失败来源保留上次进度 |
| 提醒写完了，消息还没确认就中断 | 重试后能继续处理，最终只有一条相同的提醒 |

如果你在写自己的助手，[邮件示例](./domain_context_agent.md)里有一份可以直接改的测试。它还会检查助手究竟读到了哪条消息。

## 3. 打开安装包，看看有没有漏文件 {#wheel}

可编辑安装直接读取源码，即使安装包遗漏 YAML 也可能运行正常。把 ReMe 和插件分别打成 wheel，检查归档内容。

```bash
out="$(mktemp -d)"
python -m pip wheel --no-deps -w "$out" . ./plugins/auto-finance
python -m zipfile -l "$out"/reme_auto_finance-*.whl
```

检查两个 wheel。主包提供 ReMe，插件包提供插件入口和资源。`reme-app` 与 `reme-engine` 是[主包声明的独立依赖](../../../pyproject.toml)，下一步安装时由 pip 解析。

`--no-deps` 只跳过依赖打包。除了代码，还需确认以下文件存在。

- `*.dist-info/entry_points.txt` 让 ReMe 能按名字找到插件。
- `reme_auto_finance/plugin.yaml` 声明有哪些组件和定时任务。
- `reme_auto_finance/components/agent.yaml` 保存助手的默认任务。

漏了 YAML 就检查 `[tool.setuptools.package-data]`，改完重新打包。自己的插件只提供 Step 时，不需要照搬助手模板。

**演示跑完了，再打包却报 `Multiple top-level packages`？** 服务启动后，项目里可能多了 `logs/` 和工作区目录。打包工具自动查找 Python 包时可能把它们也算进去。像[邮件查询示例](./job_step.md#package)那样，在 `[tool.setuptools]` 下写明 `packages = ["mail_status", "mail_status.steps"]`，把实现后端的子包也列进去。漏掉 `mail_status.steps`，安装后就找不到清单指向的模块。保留工作区，重新打包，检查清单里没有日志和笔记。

## 4. 换个环境，像第一次安装的人一样试 {#install}

在同一终端沿用 `out`。下面的子 Shell 切换到临时目录，创建新环境并清除 `PYTHONPATH`，避免误用源码。

```bash
(
  set -e
  cd "$out"
  unset PYTHONPATH
  python -m venv check
  source check/bin/activate
  python -m pip install "reme-ai[core]" ./reme_ai-*.whl ./reme_auto_finance-*.whl
  python -m pip check
  reme config check config=default 'plugins=["auto-finance"]'
  reme plugin list name=auto-finance
  reme run config=default 'plugins=["auto-finance"]' workspace.root=./workspace \
    manage_agent action=get_task agent_name=auto-finance
)
```

确认 `pip check` 无冲突，插件详情中的 `manifest.defaults.jobs` 包含 `run_auto_finance`。最后一次本地调用应返回 `source=default` 和完整任务，证明模板已随包安装。它不会启动定时抓取或调用模型。

如果只有最后一步失败，先看报错里缺的是哪个文件，再回到第三步核对包内路径。要试真实服务，继续看 [Auto Finance](../../../plugins/auto-finance/README.md)。

## 换成自己的插件，哪些地方要改？ {#custom}

把打包命令的插件目录和安装命令的插件 wheel 换成自己的，保留 `.` 以构建当前 ReMe。将配置和测试数据复制到 `out`，源码留在原处。

上面的子 Shell 已经退出。要继续测试安装包，先回到临时目录并激活检查环境。会话示例需提前放好 `sessions/mail.jsonl`，并设置 `MAIL_SAMPLE_ROOT`。

```bash
cd "$out" && source check/bin/activate
```

只在会话示例中执行。

```bash
export MAIL_SAMPLE_ROOT="$PWD"
```

| 示例 | 按名字校验 | 安装后再试一次 |
| --- | --- | --- |
| 会话日志 | `reme plugin list name=mail-plugin` | [反复采集](./harness_connector.md#verify)，再追加一轮，看旧消息有没有重复 |
| 领域助手 | `reme plugin list name=auto-mail` | [查看默认任务](./domain_context_agent.md#verify)，确认任务模板随包安装 |
| 存储 | `reme plugin list name=catalog-demo` | [读文件再试写入](./storage_backend.md#verify)，确认只读限制生效 |
| 新命令 | `reme plugin list name=mail-status` | [查邮件状态](./job_step.md#verify)，再故意传错一个编号 |

提交代码时，把你实际跑过的命令和结果写进 [PR 说明](../../../CONTRIBUTING_ZH.md)。
