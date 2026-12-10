# ReMe Rust 计算与全文索引

一个 crate `reme-engine`，独立发布到 crates.io 和 PyPI，由 `reme-ai` 自动安装，Python 导入名 `reme_engine`。提供 21 个内存计算操作和独立的全文索引 `RemeIndex`。Python 负责授权、文件读取与发布、索引加载与保存、超时、任务调度和 shell 语法。

这部分已有实现。应用侧 FileSystem 组件、命令适配器和异步驱动仍按根目录 [主方案](../reme_shell.md) 单独接入；安装扩展不会自动注册 `reme_shell` Job。`awk/jq/sed` 实现文档约定的受限子集。

## 安装与验证

支持标准 CPython 3.11+。普通用户只执行 `pip install reme-ai`，pip 会自动安装根目录 pyproject.toml 固定依赖的 `reme-engine==0.1.0`。ReMe 与引擎各自维护版本；只修改 Python 时，复用已发布的引擎 wheel，无须编译 Rust。

仅开发引擎或从引擎源码构建时，需要 Rust 1.88+ 和系统链接工具：

```bash
# 修改引擎后，先安装本地扩展，再安装 ReMe
python -m pip install -e ./rust
python -m pip install -e ".[dev]"

cargo test --locked --manifest-path rust/Cargo.toml
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --locked --manifest-path rust/Cargo.toml --all-targets --features python -- -D warnings

# 独立引擎：先构建 sdist，再从它构建 wheel
python -m pip install build pytest
python -m build rust --outdir dist/engine
python -m pip install --force-reinstall dist/engine/reme_engine-*.whl
python -I -m pytest -c rust/python_tests/pytest.ini rust/python_tests -q

# ReMe 主包保持纯 Python
python -m build --outdir dist/reme
```

`rust/pyproject.toml` 使用 maturin；版本通过 `dynamic = ["version"]` 读取 Cargo.toml，PyPI 与 crates.io 使用同一引擎版本。`rust/reme_engine.pyi` 由 maturin 放入 wheel 的 `reme_engine/__init__.pyi`，并生成 `py.typed` 和导入入口；无需手写第二层 Python 包。

发布目标为 Linux glibc x86_64/aarch64、macOS x86_64/arm64、Windows x86_64，共五个 cp311-abi3 wheel。每个平台的同一个 wheel 在 CPython 3.11 和 3.14 上测试；Linux 使用 manylinux2014，macOS 最低版本为 11.0。PyPy、自由线程 Python 和 musl 暂不提供 wheel。无匹配 wheel 时，从引擎 sdist 安装需要 Rust 工具链。

## 独立发布

`.github/workflows/release-engine.yml` 默认同时发布两个仓库：

| 触发方式 | 结果 |
| --- | --- |
| 推送 `engine-v0.1.0` 标签 | 校验标签与 Cargo 版本一致，构建测试后同时发布 crates.io、PyPI |
| 手动运行，两个选项保持勾选 | 从所选提交读取 Cargo 版本，同时发布两个仓库 |
| 只勾选 `publish_crates_io` | 只构建、发布 Rust crate，跳过 Python wheel |
| 只勾选 `publish_pypi` | 只发布 Python wheel 和 sdist |
| 两个都取消 | 只构建测试，不发布 |

`_build-engine.yml` 是 CI 和发版共用的构建入口；`ci-rust.yml` 仅在引擎源码或相关工作流变化时触发。所有构建检查完成后才允许发布。两个仓库的发布不能组成事务；若部分成功，手动运行同一提交并只选失败的目标。已发布的版本不能覆盖，代码变化必须升版。

首次配置：

1. GitHub 的 `crates-io` environment 添加 `CRATES_IO_TOKEN` secret，使用有发布权限的 crates.io API token。
2. PyPI 为 `reme-engine` 配置 Trusted Publisher：本仓库、`release-engine.yml`、`pypi` environment；新项目可先配置 pending publisher。
3. **先发布引擎到 PyPI，再发布依赖它的 ReMe。** 引擎升版时更新 Cargo.toml/Cargo.lock；ReMe 要采用该版本时，再更新根目录 pyproject.toml 的精确依赖。ReMe 发版不要求引擎跟着升版。

```bash
# 默认发布两个仓库
gh workflow run release-engine.yml --ref main

# 只发 PyPI；也可将 --ref 指向引擎标签或目标分支
gh workflow run release-engine.yml --ref main -f publish_crates_io=false -f publish_pypi=true

# 仅构建测试
gh workflow run release-engine.yml --ref main -f publish_crates_io=false -f publish_pypi=false
```

ReMe 的普通发布、Auto Fin、Daily Paper、Docker、Desktop 与托管部署直接安装已发布的引擎 wheel。它们不再增加 Rust 工具链或平台 wheel 筛选器。`release-python.yml` 跳过 `engine-v*` 的 GitHub Release，防止误当成 ReMe 主包发版。

构建配置参考 [maturin 元数据](https://www.maturin.rs/metadata) 和 [配置说明](https://www.maturin.rs/config.html)；crate 发布参考 [Cargo 发布文档](https://doc.rust-lang.org/cargo/reference/publishing.html)。

## 模块

所有文件为本次新增。`mod.rs` 是目录入口，不是独立 crate。

| 路径 | 职责 |
| --- | --- |
| Cargo.toml / Cargo.lock | 单 crate 构建与依赖锁 |
| pyproject.toml | 独立 PyPI 包、maturin、五平台稳定 ABI wheel 构建与测试 |
| reme_engine.pyi | Python 类型声明，由 maturin 生成包入口和 py.typed |
| ../pyproject.toml | 纯 Python 主包；固定依赖已发布的 reme-engine |
| ../.github/workflows/_build-engine.yml | CI/发版共用 Rust 检查、crate、sdist 与五平台 wheel 构建 |
| ../.github/workflows/ci-rust.yml / release-engine.yml | 按路径触发 CI；独立且可选择发布仓库的发版入口 |
| src/lib.rs | Rust 公共入口；可选 Python 绑定 |
| src/api/config.rs | 21 种操作的强类型配置与固定枚举 |
| src/api/limits.rs | 引擎共享限制和单次操作限制 |
| src/api/batch.rs | 批次、搜索/计数事件、停止范围 |
| src/api/error.rs / info.rs | 错误、协议版本与能力握手 |
| src/bindings/mod.rs | 注册 reme_engine 扩展 |
| src/bindings/engine.rs / stream.rs | Python RemeEngine/RemeStream；释放 GIL、拒绝同句柄并发 |
| src/bindings/convert.rs | 有界、严格的普通 Python 数据转换 |
| src/bindings/models.rs / error.rs | 只读 RemeBatch、事件、信息；带 code/message/details 的异常 |
| src/fulltext/ | 内置分词、文档倒排索引、BM25、内存字节编解码；不接触存储 |
| src/bindings/fulltext.rs | Python RemeIndex、RemeIndexHit、RemeIndexStats；释放 GIL、拒绝同句柄并发 |
| src/runtime/engine.rs / stream.rs | 共享预算与活跃流、供数和收尾状态机 |
| src/runtime/operation.rs | 内部 Operator 契约与上下文 |
| src/runtime/budget.rs / output.rs | 原子计费与 RAII 租约；有界输出队列 |
| src/runtime/records.rs / inputs.rs | 跨块 LF 记录；多路输入请求与 EOF |
| src/ops/mod.rs / syntax.rs / records.rs | 固定工厂、jq/awk 词元辅助、行处理驱动 |
| src/ops/search/ | matcher.rs 编译；mod.rs 匹配、上下文、文件统计 |
| src/ops/lines/ | 行范围、head/tail、字节尾部缓存 |
| src/ops/filters/ | wc/cut/uniq/tr/nl 各一个子模块 |
| src/ops/sort/ | key.rs 字段键、number.rs 精确十进制比较、merge.rs 分步归并、mod.rs 记录与输出 |
| src/ops/diff/ / digest/ | 受限 unified diff；增量 MD5、SHA-256 |
| src/ops/merge/ / codec/ | paste.rs/comm.rs 多路算法；base64.rs/hex.rs 编解码 |
| src/ops/format/ / sequence/ | parser.rs 格式检查、render.rs 转换、mod.rs 生成；任意精度整数序列 |
| src/ops/sed/ | parser.rs 地址与脚本；mod.rs 分步替换和执行 |
| src/ops/jq/ | parser.rs 语法、builtins.rs 纯 JSON 函数、value.rs 值计费、vm.rs 延续执行、mod.rs JSON 输入流 |
| src/ops/awk/ | parser.rs 语法、compile.rs 字节码、value.rs 标量、fields.rs 字段、vm.rs 执行、mod.rs 文件驱动 |
| tests/ / python_tests/ | 原生行为/资源测试；安装后真实扩展测试 |

Mirage 用于理解流协议、命令行为与模块分工，没有复制其源文件。逐项参考路径见 [Rust 方案](../reme_shell_rust.md#mirage-reuse)。

全文索引的模块、接口、BM25 语义、资源限制和 Python 存储边界见 [全文索引说明](../reme_rust_refactor.md)。当前新增原生接口，旧 Python 检索流程尚未切换。

```python
from reme_engine import RemeIndex

with RemeIndex(tokenizer="jieba", encoding="utf-8") as index:
    index.upsert("notes/a.md", "南京市长江大桥\nRust BM25")
    hit = index.search("Rust")[0]
    assert (hit.document, hit.lines) == ("notes/a.md", (2,))
    data = index.export_bytes()  # 内存 bytes；由 Python 决定是否写入存储

with RemeIndex(tokenizer="jieba", encoding="utf-8") as restored:
    restored.import_bytes(data)  # Python 已经提供数据，Rust 不读取文件
    assert restored.stats().documents == 1
```

## Python 调用

```python
import reme_engine as reme_native

reme_info = reme_native.engine_info()
assert reme_info.protocol_version == 1
assert "digest" in reme_info.supported_operations

with reme_native.RemeEngine(engine_limits={"max_streams": 16}) as reme_engine:
    with reme_engine.open(
        operation="digest",
        configuration={"algorithm": "md5"},
        operation_limits={"max_output_bytes": 1024},
    ) as reme_stream:
        reme_output = bytearray()

        def collect(reme_batch):
            reme_output.extend(reme_batch.output)
            while reme_batch.busy:
                reme_batch = reme_stream.drain()
                reme_output.extend(reme_batch.output)
            return reme_batch

        collect(reme_stream.drain())
        reme_input = b"abc"
        reme_offset = 0
        while reme_offset < len(reme_input):
            reme_batch = reme_stream.feed(reme_input[reme_offset:])
            reme_offset += reme_batch.consumed
            reme_batch = collect(reme_batch)
            if reme_batch.done:
                break
        reme_result = collect(reme_stream.finish())
        assert reme_result.status == 0
        assert reme_output.decode() == "900150983cd24fb0d6963f7d28e17f72"
```

`RemeBatch` 字段：`consumed/output/events/status/busy/done/stop_scope`。`status` 只在正常收尾且无剩余工作时出现。`busy=True` 必须继续 `drain()`；`done=True` 看 `stop_scope` 决定停当前文件（`input`）或整个操作（`operation`），仍要排空和收尾。输入块最多 65536 字节，按实际 `consumed` 推进，不能默认整块用完。

| 场景 | 驱动 |
| --- | --- |
| 单输入 | 初始 drain → feed/drain → finish/drain |
| search/sed/awk/jq 文件 | 先 drain 初始工作，再 begin_file(logical_path) → 初始 drain → feed/drain → end_file/drain；最后 finish/drain |
| diff/comm/paste | wants() 取得输入号 → feed_input/end_input；每步排空；wants=None 后 finish |
| format/sequence/jq -n | 不供数，drain 至 busy=False → finish/drain |

`logical_path` 仅是标签。单句柄并发调用立即报 `INVALID_STATE`，不同句柄可并行。释放 GIL 不会让同步调用变成 asyncio；应用需有界 worker。`validate()` 只编译，不执行 awk BEGIN 或生成器。使用 `RemeEngineError.code/message/details`；无搜索匹配或 diff 不同返回状态 1。取消不执行 awk END，始终在 finally 或上下文管理器中关闭句柄。

## 配置

严格字典，未知键拒绝；省略使用默认值。完整字段/默认值在 [config.rs](src/api/config.rs) 和 [limits.rs](src/api/limits.rs)。字节字段接受 Python bytes、UTF-8 字符串或字节整数列表。

| operation | 配置重点 |
| --- | --- |
| search | pattern/fixed/ignore_case、context_before/after、invert/count_only/quiet/max_count/files_with_matches；输出事件 |
| line_select | start/end，从 1 开始，包含两端 |
| head/tail | count、unit=lines/bytes；tail from_start 支持正数行号 |
| wc | 无配置；LF 行数、ASCII 空白分词、字节数事件 |
| cut | ranges=[[start,end或None],...]、单字节 delimiter、suppress_undelimited |
| uniq | count/only_duplicates/only_unique |
| sort | numeric/reverse/unique、delimiter、keys；精确十进制前缀比较 |
| diff | labels=[left,right]、context；UTF-8 unified diff |
| digest | algorithm=md5/sha256；小写 hex，不附加换行或文件名 |
| tr | set1/set2/delete/squeeze/complement，字节范围与 ASCII 类 |
| nl | number_mode=all/nonempty、start/increment/width/separator |
| paste/comm | input_count/delimiters/serial；suppress_columns=[1,2,3] 的子集 |
| base64/hex | decode/wrap_columns；plain/reverse/columns/group/skip/length |
| format | format/arguments，%s/%d/%i/%f/%%，受限宽度、精度与转义 |
| sequence | start/step/end，整数或整数字符串；separator |
| sed | scripts/quiet/extended；数字/范围/正则地址，p/d/q、s///g、& 和捕获引用 |
| jq | program/raw_output/compact/null_input/exit_status/variables；纯 JSON 访问、迭代、构造、条件、算术与固定函数 |
| awk | program/field_separator/assignments；BEGIN/END、模式/动作、字段/变量/数组、条件/循环、next/exit、print/printf、固定函数 |

没有文件加载、环境读取、系统命令或扩展模块入口。`for/xargs/test/tee/ls/find/write/edit` 等留在 Python 层，不是 Rust operation。Rust regex 不支持回溯引用和环视；sed 替换字符串支持捕获引用。

## 资源与执行边界

默认 16 流、每流状态 16 MiB、共享 64 MiB、输入/输出块 64 KiB、每步工作额度 20000。操作 `max_state_bytes` 只能收窄引擎限制。默认输出 8 MiB、记录 256 KiB、sort 4 MiB/50000 行、diff 两输入合计 2 MiB/20000 行、程序 32 KiB、VM 100 万步。事件也计入输出。`max_vm_stack <= 512`、`max_value_depth <= 128`，限制值均为正数。

共享状态由原子计费和 RAII 释放，不以全局计算锁串行所有流。`allocated_bytes` 是引擎计费状态，不是进程 RSS；交给 Python 的输出由宿主管理。

协作分步不是硬实时超时。单次正则匹配、JSON 值解析/编码、受限 diff 和部分值构造仍是有界但不可中断的库调用；取消在当前调用返回后串行执行。硬杀和 RSS 限制需要另行设计进程隔离。
