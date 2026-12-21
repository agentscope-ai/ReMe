# Linux 小文件读取与搜索评测

[English](README.md) · [原始数据](small.json) · [复现实验](#复现实验)

三组常驻进程预热后，每项任务各测 100 次。`cat` 读取一篇 128 B 到 64 KiB 的笔记。`rg` 分别搜索 4、16、32、64 篇 1 KiB 笔记，每篇命中一行。耗时包含输出传输，不含进程启动。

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

三组进程在同一台 Intel Xeon Platinum 8369B 服务器的 4 个物理核上轮换执行。测试使用本地 ext4、glibc 2.35、Python 3.12.14 和 reme-engine 0.1.3。

## 复现实验

在 Linux 上准备 Python 3.11+、Git、Bash、GNU coreutils、grep、sed 和 ripgrep。在仓库根目录运行以下命令。

```bash
python3 -m pip install -e ".[core,dev]"
bash benchmark/performance/run.sh --published
```

[运行脚本](run.sh)从本地 Git 历史导出[发布版本](https://github.com/agentscope-ai/ReMe/commit/11a7df86e19de6892e7fbc5403e1fceef242850b)，在临时目录中运行，不切换分支。去掉 `--published` 可测试当前工作区。只跑一轮可用 `bash benchmark/performance/run.sh --repeats 1`。

脚本会打印结果目录，其中包含原始记录 `small.json`、完整表格 `report.md` 和首页表格 `zh.md`、`en.md`。发布时在同一台机器上单独补测了 64 KiB 读取和 64 篇搜索。脚本会一次跑完全部 13 项。

只需从已发布的样本重建表格时，运行 `python3 -m benchmark.performance report benchmark/performance/small.json`。

[测试用例](shell/small.py) · [一致性检查](shell/cases.py) · [计时与校验](shell/suite.py)
