"""Exercise native full-text indexing through the installed Python API."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from reme_engine import RemeEngine, RemeEngineError, RemeIndex, RemeIndexHit, RemeIndexStats


def test_native_results_and_document_replacement():
    with RemeIndex() as index:
        index.upsert("notes/a.md", b"apple apple\npear\napple")
        result = index.search("APPLE")
        assert isinstance(result, tuple)
        hit = result[0]
        assert isinstance(hit, RemeIndexHit)
        assert (hit.document, hit.lines, hit.lines_truncated) == ("notes/a.md", (1, 3), False)
        stats = index.stats()
        assert isinstance(stats, RemeIndexStats)
        assert (stats.documents, stats.terms, stats.tokens) == (1, 2, 4)
        for obj, name in [(hit, "score"), (stats, "documents")]:
            with pytest.raises(AttributeError):
                setattr(obj, name, 42)
        index.upsert("notes/a.md", "Rust 中文")
        assert index.search("apple") == ()
        assert index.search("Rust")[0].lines == (1,)
        assert index.delete("notes/a.md") is True
        assert index.delete("notes/a.md") is False
        assert index.stats().allocated_bytes == 0
    # Results are detached from the index lifecycle.
    assert hit.lines == (1, 3)
    with pytest.raises(RemeEngineError) as error:
        index.stats()
    assert error.value.code == "INVALID_STATE"
    index.close()


@pytest.mark.parametrize("tokenizer", ["regex", "jieba"])
def test_tokenization_encoding_and_technical_terms(tokenizer):
    with RemeIndex(tokenizer=tokenizer, encoding="gbk", stopwords=[" the "]) as index:
        index.upsert("中文", "南京市长江大桥\nBaseFileSystem C++ C# R the".encode("gbk"))
        for query in ["长江大桥", "base", "file", "system", "C++", "C#", "R"]:
            assert index.search(query)[0].document == "中文"
        assert index.search("the") == ()
        assert index.search("C") == ()
        index.upsert("unicode", "Emoji 😀 Rust")  # str does not use the byte encoding.
        assert index.search("Emoji")[0].document == "unicode"


def test_filters_and_line_truncation():
    with RemeIndex(index_limits={"max_lines_per_hit": 1}) as index:
        index.upsert("b", "apple\napple")
        index.upsert("a", "apple\napple")
        assert [hit.document for hit in index.search("apple")] == ["a", "b"]
        assert index.search("apple", allowed_documents=[]) == ()
        hits = index.search("apple", allowed_documents=("b", "missing"))
        assert len(hits) == 1
        assert (hits[0].document, hits[0].lines, hits[0].lines_truncated) == ("b", (1,), True)


def test_export_and_import_work_with_python_owned_memory_storage():
    # This mapping stands for any custom Python read/write implementation.
    storage = {}
    with RemeIndex() as index:
        index.upsert("a.md", "ReMe Rust\nRust")
        expected = [(hit.document, hit.score, hit.lines) for hit in index.search("Rust ReMe")]
        data = index.export_bytes()
        assert type(data) is bytes
        storage["fulltext"] = data
    with RemeIndex() as restored:
        restored.upsert("obsolete", "old")
        restored.import_bytes(storage["fulltext"])
        assert restored.stats().documents == 1
        assert [(hit.document, hit.score, hit.lines) for hit in restored.search("Rust ReMe")] == expected
        assert restored.export_bytes() == data
        with pytest.raises(RemeEngineError):
            restored.import_bytes(data[:-1])
        assert restored.export_bytes() == data
    with RemeIndex(lowercase=False) as incompatible:
        with pytest.raises(RemeEngineError) as error:
            incompatible.import_bytes(data)
        assert error.value.code == "INVALID_CONFIG"


def test_failed_updates_keep_the_old_index():
    with RemeIndex(index_limits={"max_tokens_per_document": 2}) as index:
        index.upsert("a", "original")
        data = index.export_bytes()
        with pytest.raises(RemeEngineError) as error:
            index.upsert("a", "too many words")
        assert error.value.code == "LIMIT_EXCEEDED"
        with pytest.raises(RemeEngineError):
            index.upsert("a", b"\xff")
        assert index.export_bytes() == data


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tokenizer": "unknown"},
        {"encoding": "unknown"},
        {"k1": 0},
        {"b": float("nan")},
        {"b": 1.5},
        {"stopwords": "the"},
        {"stopwords": [1]},
        {"index_limits": {"unknown": 1}},
        {"index_limits": {"max_documents": True}},
        {"index_limits": {"max_index_bytes": 0}},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(RemeEngineError):
        RemeIndex(**kwargs)


def test_mutable_buffers_and_unbounded_iterators_are_rejected():
    with RemeIndex() as index:
        for content in [bytearray(b"text"), memoryview(b"text"), 12, None]:
            with pytest.raises(RemeEngineError):
                index.upsert("a", content)
        with pytest.raises(RemeEngineError):
            index.search("word", allowed_documents=iter(["a"]))
        with pytest.raises(TypeError):
            index.import_bytes(bytearray())


@pytest.mark.parametrize("sequence", [list, tuple])
def test_sequence_subclasses_cannot_replace_native_iteration(sequence):
    class NativeSequence(sequence):
        def __iter__(self):
            raise AssertionError("Python iterator must not be called")

        def __len__(self):
            raise AssertionError("Python length override must not be called")

    with RemeIndex(stopwords=NativeSequence(["the"])) as index:
        index.upsert("a", "apple the")
        assert index.search("the") == ()
        assert index.search("apple", allowed_documents=NativeSequence(["a"]))[0].document == "a"


def test_independent_indexes_and_file_engine_have_independent_lifecycles():
    def compute(number):
        with RemeIndex() as index:
            key = f"doc{number}"
            index.upsert(key, "apple pear")
            return index.search("apple")[0].document

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(compute, range(12))) == [f"doc{i}" for i in range(12)]
    with RemeIndex() as index:
        engine = RemeEngine()
        index.upsert("a", "apple")
        engine.close()
        assert index.search("apple")[0].document == "a"


def test_index_work_can_run_in_an_asyncio_worker():
    async def scenario():
        started = Event()

        def compute():
            with RemeIndex() as index:
                started.set()
                index.upsert("a", "apple pear\n" * 100_000)
                assert index.search("apple")[0].lines_truncated

        task = asyncio.create_task(asyncio.to_thread(compute))
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.001)
            if started.is_set():
                ticks += 1
        await task
        assert ticks > 1

    asyncio.run(scenario())
