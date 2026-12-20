# ReMe Benchmark

用同一批文件回答两个问题。**相同脚本能得到相同结果吗？完成同一件事要多久？**

[Linux 实测报告](results/README.md) · [性能优化与验收](OPTIMIZATION.md) · [glibc 2.35 样本](results/linux.json) · [脚本和预期答案](shell/cases.py)

| 执行组 | 读写对象 | 适合回答的问题 |
| --- | --- | --- |
| Linux Bash + GNU 工具 + ripgrep | 普通文件 | 传统命令得到什么结果，需要多久？ |
| ReMe Local | 独立目录中的普通文件 | 在本地文件上换成 ReMe Shell 有多大差异？ |
| ReMe SQLite | 同一磁盘上的 SQLite 数据库 | 保持 ReMe 和脚本不变，只换存储会怎样？ |

Bash 与 SQLite 的对比同时改变了 Shell 和存储。要判断存储的影响，看 SQLite 与 Local。不同任务的输入、输出和工作量不同，分别报告耗时。

## 复现

从仓库根目录运行。使用 Python 3.11+、当前检出版本的 ReMe 依赖及 [pyproject.toml](../pyproject.toml) 固定的引擎。正式对照使用 Linux，安装 Bash、GNU coreutils、grep、sed 和 ripgrep，确保命令在 PATH 中。所有 Shell 输入均由仓库里的固定脚本生成，工作区为独立临时目录，无需模型或已有服务。

```bash
python -m benchmark shell --check-only > checks.json
python -m benchmark report checks.json

python -m benchmark shell --mode both --sizes 100 1000 --repeats 30 > shell.json
python -m benchmark report shell.json
python -m benchmark report shell.json --readme en
python -m benchmark report shell.json --readme zh
```

首页的结果一致性表由 `shell` 样本生成，小文件性能表由 `small` 样本生成。两者都支持 `report --readme en` 和 `report --readme zh`。

默认只跑 `warm`。使用 `--mode cli` 可单独测客户端。进度写入 stderr，结果 JSON 写入 stdout。用 `python -m benchmark report benchmark/results/linux.json` 可直接重建已发布的两组表格，只需要 Python 标准库。新实验应另存文件，确认环境、失败项和样本数后再更新首页。

本次发布结果使用 glibc 2.35。预热和 CLI 各跑两批，每批 30 轮，三组在同一个任务内轮换执行。表格根据合并后的 60 次原始耗时计算中位数和 P95。具体 CPU 分配、工具版本、机器负载与复现命令见[实验环境](results/README.md#environment)。

## 小文件读取

[30 项实测](results/small.md)单独测常驻进程。单篇读取覆盖 128 B 到 32 KiB，8 KiB 笔记另测按行读取、计数、搜索和预览。多文件读取固定 16 KiB 总量，分别读 1、4、16、64 个文件。另用 4、16、32 篇 1 KiB 笔记测搜索命中、无命中和管道计数。

```bash
python -m benchmark small --repeats 100 > small.json
python -m benchmark small --baseline ../reme-before --repeats 100 > comparison.json
python -m benchmark report comparison.json --readme zh
python -m benchmark report benchmark/results/small.json
```

第一条命令比较 Bash、Local、SQLite。第二条额外启动一个 Local 进程，加载指定源码目录中的 `reme/`。该目录必须可信，两版共用当前解释器和引擎。各组轮换执行，改前耗时除以改后耗时得到 Local 提速倍数。发布的表格只使用校验通过且样本数完整的结果。

## 如何校验

1. [执行器](shell/runners.py) 为三组准备相同的工作区，逐文件核对内容。脚本里的 `@` 分别替换成 `project` 和 `remefs://project`。固定 `LC_ALL=C`，脚本不依赖上次调用设置的变量或工作目录。
2. [校验器](shell/suite.py) 对照预期答案，检查 stdout、stderr、退出码、文件名和完整文件内容，并计算三组两两一致的用例数。Bash 参照错误会中止评测。ReMe 预热进程额外检查变更路径、截断、超时和引擎错误。CLI 只使用用户可观察的输出、状态和文件变化。
3. 只对没有顺序要求的多文件 `rg` 结果移除行首的 `remefs://` 并排序，保留行号、重复次数和行尾。其他结果逐字节比较，包括换行和空格。无匹配的 `rg` 应返回 1，管道则检查最后一条命令的退出状态。
4. 如果某次写入后的文件不符合预期，先记录该步的实际结果和差异，再按下一步需要的文件状态恢复该后端。这样一次移动失败不会导致后续删除也被判错。

| 场景 | 数量 | 覆盖范围 |
| --- | ---: | --- |
| 读取与检索 | 10 | 中文、空文件、空行、末行无换行、带空格的文件名、行范围、行号、无匹配、通配符和隐藏文件 |
| 管道与控制流 | 7 | 预览、排序去重、取字段、循环、条件分支和管道退出状态 |
| 写入与文件变化 | 5 | 重定向、追加、`tee`、移动、删除，逐步检查工作区 |

这 22 个用例只覆盖列出的行为。权限、超时、输出上限和不支持的语法由 ReMe 自身契约约束，不计入 Bash 对照分母。

## 如何计时

| 口径 | Linux Bash | ReMe Local / SQLite |
| --- | --- | --- |
| `warm` | 已启动的 Bash，包含脚本内启动外部命令的成本 | 已初始化的 FileSystem，每次执行 `FileSystem.shell`，包含解析、授权、存储和结果收集 |
| `cli` | 每次新启动 `bash --noprofile --norc -c` | 每次新启动 `python -m reme.reme shell`，经本机 HTTP 访问已启动的独立服务 |

预热组从发送脚本开始计时，到通过管道收齐输出、错误和状态为止。CLI 组从创建进程前计时到进程退出并收齐输出为止。两组均排除初始化工作区、启动常驻进程、准备输入、结果校验和诊断采样。CLI 服务仅在本机监听，使用 `file_system` 预设，关闭后台索引任务。

每个任务先做一次不计时的预热和校验，再按 Local → SQLite → Bash、SQLite → Bash → Local、Bash → Local → SQLite 循环轮换。每轮检查输出，写入前恢复初始文件，写入后核对完整内容。读取任务在预热和最后一轮后核对工作区。失败任务返回非零状态，对应单元格显示 FAIL，缺少有效样本时不计算倍数。

表格每格为中位数 / P95，单位为毫秒。P95 取升序第 `ceil(0.95 × N)` 个样本。详细报告列出中位耗时比，例如 SQLite/Local 为 1.20× 表示 SQLite 在该任务多花 20% 时间。追加测到命令返回为止，不能据此推断断电持久性。

| 任务 | 输入和验收 |
| --- | --- |
| `cat` | 完整读取 1 或 32 KiB |
| `sed` | 从 1 或 4 MiB 中文日志取第 101–120 行，每行 128 字节 |
| `head` | 4 MiB 日志中，8 条命中在开头或结尾，或全文件仅 1 条。按行序最多返回前 5 条 |
| `rg` / `miss` | 100 或 1,000 篇 1 KiB 笔记，每篇命中一次或全部未命中。完整输出在 64 KiB 以内 |
| `dedup` | 合并同一批笔记，用 grep 和 sort 去重，默认得到 10 条唯一待办 |
| `append` | 在 1 或 4 MiB 日志后追加 1 字节 |

## 分析开销

```bash
python -m benchmark preview --files 100 --repeats 30
python -m benchmark scaling --backend local --files 1000 --repeats 4
python -m benchmark scaling --backend sqlite --files 1000 --repeats 4
python -m benchmark storage --files 1000 --mib 1 4 --repeats 30
python -m benchmark update --sizes 100 1000 --repeats 30
python -m benchmark filter --sizes 20000 100000 --repeats 30
```

- **管道预览**在每组内部交替测完整搜索和 `rg | head -n 5`。分别让每篇、每 20 篇、全目录仅一篇命中。先核对完整命中集合，再逐字节比较该组完整输出的前五行。仅此诊断将外部 ripgrep 设为 `-j 1` 以稳定目录顺序。另跑一次统计实际读取的文件数，流式读取按打开的文件计，批读按返回的文件数计。此项不代表系统调用次数。
- **并发搜索**在同一 FileSystem 上同时发起 1、4、8 次搜索，分别记录每个请求的时间、每 5 毫秒唤醒协程的额外等待，以及 Linux 进程累计峰值 RSS。预热时单独统计引擎和存储的后台提交次数。
- **存储**测遍历空文件和追加 1 字节。单独统计 `stat` 调用次数和 Python 分配峰值。峰值不含 Rust、SQLite 或操作系统的全部内存。
- **索引更新**在已有内存索引上替换 1 篇、替换 10 篇或删除 1 篇，与重建对照。核对文档数、新旧词、查询排名、得分和证据行。
- **候选过滤**允许 1、100、1,000 或全部文档，比较引擎内筛选和取回完整排名后在 Python 过滤，核对前十名及证据行。

## 检索质量

准备 `project/` 下的 Markdown 和逐行 JSON 标注。路径相对工作区，行号从原文件第 1 行算起。下面的小例子用于检查运行流程。

```bash
workspace=$(mktemp -d)
mkdir -p "$workspace/project"
printf '# Release\nSQLite rollback plan\n' > "$workspace/project/release.md"
echo '{"query":"SQLite rollback","path":"project/release.md","lines":[2]}' > "$workspace/queries.jsonl"
python -m benchmark quality "$workspace" "$workspace/queries.jsonl" --windows 4 8 16
```

比较按行、按文件和位置窗口检索的前五名文件命中率、证据行召回率、索引大小和查询耗时。省略 JSONL 时从语料抽词生成弱标注，只适合回归检查。对外报告质量需要独立标注并区分语言和跨行证据。
