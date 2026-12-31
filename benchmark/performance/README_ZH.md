# Linux 小文件读取与搜索评测

[English](README.md) · [原始数据](small.json) · [复现实验](#复现实验)

Bash 直接读 Linux 文件。ReMe Shell 用同一组命令读两种存储，Local 是普通文件，SQLite 是数据库。下面分别比较耗时和结果一致性。

## 怎么读这张表？

以 Local 的 `rg-16` 为例，100 次耗时从小到大排序后，中间两次的平均值是 3.74 毫秒（中位数），第 95 次是 3.83 毫秒（P95）。搜索范围扩大到 64 篇时，中位数为 8.40 毫秒。

每个常驻进程预热后各测 100 次。`cat` 读一篇 128 B 到 64 KiB 的笔记。`rg` 搜索 4、16、32 或 64 篇 1 KiB 笔记，每篇命中一行。计时包含输出传输，不含进程启动和模型调用。

| 任务（中位数 / P95，毫秒） | Bash | ReMe Local | ReMe SQLite |
| --- | ---: | ---: | ---: |
| `cat-128B` | 0.54 / 0.58 | 0.72 / 0.84 | 0.76 / 0.84 |
| `cat-512B` | 0.51 / 0.61 | 0.80 / 0.86 | 0.81 / 0.84 |
| `cat-1KiB` | 0.51 / 0.61 | 0.81 / 0.86 | 0.82 / 0.85 |
| `cat-2KiB` | 0.50 / 0.53 | 0.82 / 1.10 | 0.83 / 1.08 |
| `cat-4KiB` | 0.50 / 0.55 | 0.85 / 0.88 | 0.84 / 0.88 |
| `cat-8KiB` | 0.50 / 0.52 | 0.87 / 0.91 | 0.88 / 0.91 |
| `cat-16KiB` | 0.50 / 0.53 | 0.93 / 0.97 | 0.94 / 0.97 |
| `cat-32KiB` | 0.52 / 0.63 | 1.06 / 1.12 | 1.08 / 1.11 |
| `cat-64KiB` | 0.58 / 0.70 | 1.32 / 1.44 | 1.28 / 1.39 |
| `rg-4` | 3.74 / 4.81 | 2.72 / 2.83 | 2.48 / 2.56 |
| `rg-16` | 3.78 / 3.95 | 3.74 / 3.83 | 3.34 / 3.41 |
| `rg-32` | 3.87 / 4.58 | 5.13 / 5.24 | 4.44 / 4.57 |
| `rg-64` | 4.00 / 4.33 | 8.40 / 8.68 | 7.01 / 7.18 |

| 结果一致性 | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |
| --- | ---: | ---: | ---: |
| 读取与检索 | 10/10 | 10/10 | 10/10 |
| 管道与控制流 | 7/7 | 7/7 | 7/7 |
| 写入与文件变化 | 5/5 | 5/5 | 5/5 |
| 合计 | 22/22 | 22/22 | 22/22 |

## 跑出来的结果一样吗？

三组两两比较，22 个用例的退出码、输出和文件变化都一致。包含路径的指定用例会先去掉 `remefs://` 前缀并排序。结论只覆盖表中的用例。

三组进程在同一台 Intel Xeon Platinum 8369B 服务器的 4 个物理核上轮换执行。测试使用本地 ext4、glibc 2.35、Python 3.12 和 reme-engine 0.1。

## 复现实验

只核对表格，在仓库根目录用 Python 3.11+ 读取已发布的样本即可。

```bash
python -m benchmark.performance report benchmark/performance/small.json
```

要重新计时，在 Linux 上准备 Git、Bash、GNU coreutils、grep、sed 和 ripgrep。[运行脚本](run.sh)的 `--published` 从 [402a032a](https://github.com/agentscope-ai/ReMe/commit/402a032ae85ff3cb10d363b9488e7f17b1ceee13) 导出 `reme/`，并从 [0cbe694b](https://github.com/agentscope-ai/ReMe/commit/0cbe694bc75fc3622e8ab68be9f21525f158719c) 导出配套的评测脚本。请使用包含这两个提交的完整 Git 仓库，在独立环境安装源码版本锁定的引擎。

```bash
git worktree add --detach ../reme-perf 402a032ae85ff3cb10d363b9488e7f17b1ceee13
python3 -m venv ../reme-perf/.venv
source ../reme-perf/.venv/bin/activate
python -m pip install -e "../reme-perf[core,dev]"
bash benchmark/performance/run.sh --published
```

脚本输出目录中有原始记录 `small.json`、完整表格 `report.md` 和摘要 `zh.md`、`en.md`。本次脚本会运行全部 13 项。发布数据中的 64 KiB 读取和 64 篇搜索是在同一台机器上单独补测的。

要测当前代码，切回当前仓库的 Python 环境，去掉 `--published`。加 `--repeats 1` 可先试跑一轮。

[测试用例](shell/small.py) · [一致性检查](shell/cases.py) · [计时与校验](shell/suite.py) · [统计方法](common.py) · [生成表格](report.py)
