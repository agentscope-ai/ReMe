# 插件测试与打包

你在自己电脑上能看到 Auto Finance，别人安装后却找不到它。先分清三件事。源码能加载吗？给它一条消息，它能处理对吗？发给别人的安装包里，代码和配置都在吗？

下面用仓库里的 [Auto Finance](../../../plugins/auto-finance/README.md) 跑一遍。你可以把同样的检查用在自己的插件上。测试使用模拟数据和临时工作区。安装依赖可能需要联网，全程不用配置模型密钥。

## 1. 先确认装的是哪一份 {#source}

在仓库根目录打开 Bash 或 Zsh，激活一个独立的 Python 3.11+ 环境。只安装和验证你信任的代码，校验时会导入插件。

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-finance
reme plugins validate ./plugins/auto-finance
reme plugins validate auto-finance
reme plugins show auto-finance
```

两次校验都应该看到 `Valid ReMe plugin: auto-finance`。第一条让 ReMe 去指定目录读源码，第二条让它自己找已安装的插件。最后看 `show` 输出，别把这三个名字混了。

在 `show` 的输出里，`Distribution` 是 `reme-auto-finance`，`Entry point` 是 `reme_auto_finance`，`Default jobs` 里应有 `run_auto_finance`。要核对它们从哪里来，回到[插件清单](./manifest.md#entry)。

**目录能过，按名字失败？** 先对照 `command -v reme` 和 `python -m pip --version` 的路径。再查 [pyproject.toml](../../../plugins/auto-finance/pyproject.toml) 里的 `reme.plugins` 入口。改过入口要重新安装。[校验命令](../../../reme/plugin/validation.py)会检查导入和配置，业务结果要靠下一步验证。

## 2. 故意让同一条消息来两遍 {#tests}

假设一条快讯连续出现两次，第三次更正了正文。只按标题判断，可能漏掉更正。每次都当新消息，又会重复打扰用户。先挑这个用例，再跑整套插件测试。

```bash
python -m pytest plugins/auto-finance/tests -q -k same_source_revision
python -m pytest plugins/auto-finance/tests -q --tb=short
```

第一条只选中一个测试，看到 `1 passed` 即可。`deselected` 指这次没选中的其他用例。写自己的测试时，可以照着[这些用例](../../../plugins/auto-finance/tests/test_auto_finance.py)做。用 `tmp_path` 隔开每次运行的数据，固定时间，替换外部请求和模型回复，保留真正的 Job 和收件箱。

| 给插件什么输入 | 检查什么结果 |
| --- | --- |
| 同一条消息重复出现，后来正文有更正 | 原版本只处理一次，更正的内容还能读到 |
| 没有新消息，行情也没有更新 | 跳过模型调用，原来的笔记保持不变 |
| 一个来源超时，另一个正常 | 正常来源继续处理，失败来源保留上次进度 |
| 提醒写完了，消息还没确认就中断 | 重试后能继续处理，最终只有一条相同的提醒 |

如果你在写自己的助手，[邮件示例](./domain_context_agent.md)里有一份可以直接改的测试。它还会检查助手究竟读到了哪条消息。

## 3. 打开安装包，看看有没有漏文件 {#wheel}

`-e` 安装让 Python 直接读源码。即使打包漏了 `agent.yaml`，开发时也可能一切正常。wheel 是可以交给别人安装的 `.whl` 文件。下面把当前仓库的 ReMe 和插件各打成一个包，放进新的临时目录。

```bash
out="$(mktemp -d)"
python -m pip wheel --no-deps -w "$out" . ./plugins/auto-finance
python -m zipfile -l "$out"/reme_auto_finance-*.whl
```

`--no-deps` 只让这一步少打包依赖。安装时仍要装依赖。除了 `.py` 文件，特别留意下面三项。

- `*.dist-info/entry_points.txt` 让 ReMe 能按名字找到插件。
- `reme_auto_finance/plugin.yaml` 声明有哪些组件和定时任务。
- `reme_auto_finance/agent.yaml` 保存助手的默认任务。

漏了 YAML 就检查 `[tool.setuptools.package-data]`，改完重新打包。自己的插件只提供 Step 时，不需要照搬助手模板。

**演示跑完了，再打包却报 `Multiple top-level packages`？** 服务启动后，项目里可能多了 `logs/` 和工作区目录。打包工具自动查找 Python 包时可能把它们也算进去。像[邮件查询示例](./job_step.md#package)那样，在 `[tool.setuptools]` 下写明 `packages = ["mail_status"]`，换成自己的包名即可。保留工作区，重新打包，检查清单里没有日志和笔记。

## 4. 换个环境，像第一次安装的人一样试 {#install}

接着用同一个终端，让 `$out` 仍指向刚才的目录。括号里面的命令在独立的 Shell 中运行，结束后会自动回到原来的目录和环境。

```bash
(
  set -e
  cd "$out"
  unset PYTHONPATH
  python -m venv check
  source check/bin/activate
  python -m pip install "reme-ai[core]" ./reme_ai-*.whl ./reme_auto_finance-*.whl
  python -m pip check
  reme plugins validate auto-finance
  reme plugins show auto-finance
  reme start 'plugins=["auto-finance"]' job=manage_agent \
    action=get_task agent_name=auto-finance workspace_dir=./workspace
)
```

`pip check` 应该报告依赖没有冲突。`show` 应列出 `run_auto_finance`。最后一条命令只在本机执行一次，看到 `source` 为 `default` 和完整的 `task`，就说明新环境能从安装包读到默认任务。它不会启动定时抓取，也没有验证真实行情或模型效果。

如果只有最后一步失败，先看报错里缺的是哪个文件，再回到第三步核对包内路径。要试真实服务，继续看 [Auto Finance](../../../plugins/auto-finance/README.md)。

## 换成自己的插件，哪些地方要改？ {#custom}

上面的打包命令从 ReMe 仓库根目录执行。自己的插件如果在仓库外，把 `./plugins/auto-finance` 换成插件的绝对路径，保留 `.` 来打包当前 ReMe。安装时也换成自己生成的 wheel。最后一步根据插件的用途来选。

先把配置和测试数据复制到临时目录，别把插件源码一起复制过去。会话日志示例还要在这个目录下放好 `sessions/mail.jsonl`，然后执行下面这行。校验时就会读取这个变量，换终端后要重新设置。

```bash
export MAIL_SAMPLE_ROOT="$PWD"
```

| 示例 | 按名字校验 | 安装后再试一次 |
| --- | --- | --- |
| 会话日志 | `reme plugins validate mail-plugin` | [反复采集](./harness_connector.md#verify)，再追加一轮，看旧消息有没有重复 |
| 领域助手 | `reme plugins validate auto-mail` | [查看默认任务](./domain_context_agent.md#verify)，确认任务模板随包安装 |
| 存储 | `reme plugins validate catalog-demo` | [读文件再试写入](./storage_backend.md#verify)，确认只读限制生效 |
| 新命令 | `reme plugins validate mail-status` | [查邮件状态](./job_step.md#verify)，再故意传错一个编号 |

提交代码时，把你实际跑过的命令和结果写进 [PR 说明](../../../CONTRIBUTING_ZH.md)。
