# Rust 引擎与 Python 接口

从一行 `head -n 1` 追到 Rust，可以看到文件读取、字节计算和命令退出是三件事。ReMe 的文件层负责路径和权限。`reme-engine` 通过 [Python 接口](../../engine/reme_engine.pyi) 接收已授权的数据。对 Shell 而言，输入是字节块，输出是字节或事件。

![文件层授权后输入两行，head 只消费第一行的六个字节，结束调用再取状态](../figure/reme5/stream.svg)

## 为什么只消费了六个字节？ {#head}

在安装 ReMe 的环境里运行。这里只使用内存里的两行文本，无需启动服务。

```python
from reme_engine import RemeEngine

with RemeEngine() as engine:
    with engine.open("head", {"count": 1}) as stream:
        batch = stream.feed(b"first\nsecond\n")
        print(batch.output, batch.consumed, batch.done)
        print(stream.finish().status)
```

```text
b'first\n' 6 True
0
```

第一行含换行符，共六个字节。`done` 表示这次操作已经不需要更多输入。`finish()` 给出最终状态。要判断上游还能不能提前停，另看 [Shell 管道中的写入和退出状态](./shell_engine.md)。

## 驱动任意长度的输入 {#protocol}

上例只有一个很小的输入块。实现通用调用方时，按[流协议](../../engine/README_ZH.md)处理每次返回的 `RemeBatch`。

1. 用 `resolve_limits` 取实际的 `input_chunk_bytes`，按这个上限切分输入。调用 `open` 后先取启动时可能产生的输出。
2. `feed` 后只按 `consumed` 推进输入偏移，保留尚未处理的字节。接收 `output` 和 `events`。若 `busy` 为真，持续 `drain()` 取完当前批的输出，再决定是否继续输入。
3. 到达输入末尾或 `done` 后调用 `finish()`，同样处理剩余输出并检查 `status`。跨文件搜索还要标注文件边界，才能还原路径和行号。

## 改动应该落在哪一层？ {#source}

| 问题 | 从这里跟踪 |
| --- | --- |
| 路径不可读，或后端给出的字节不对 | [授权和文件读取](../../reme/plugins/file_system/runtime/files.py) → [存储实现](../../reme/plugins/file_system/components/storage/) |
| 字节正确，但提前停止或输出不对 | [异步驱动](../../reme/plugins/file_system/components/file_system/engine.py) → [绑定](../../engine/src/bindings/stream.rs) → [流状态](../../engine/src/runtime/stream.rs) → [行操作](../../engine/src/ops/lines.rs) |
| `search` 候选排序有误 | [全文索引](./indexes/full_text.md)和 [Rust 评分](../../engine/src/fulltext/search.rs) |
| 新的 JSONL 行还没进入会话 | [游标和增量读取](../../engine/src/watcher/jsonl.rs)及[采集器的轮次判断](./data_collection.md) |

应用按照 [pyproject.toml](../../pyproject.toml) 安装固定版本的引擎。改 Rust 后，在独立环境里运行[原生测试和新 wheel 的 Python 测试](../../engine/README_ZH.md)。只重启服务仍会加载原先安装的扩展。
