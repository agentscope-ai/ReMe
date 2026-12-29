"""Check Python index results, snapshots and input conversion."""

import pytest
from reme_engine import RemeEngineError, RemeIndex, RemeIndexHit, RemeIndexStats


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


def test_prepared_index_update_is_invisible_until_applied_and_consumed_once():
    with RemeIndex() as index, index.empty_like() as delta:
        index.upsert("retired", "previous")
        delta.upsert("current", "replacement")
        update = index.prepare_update(["retired"], [delta.export_documents(["current"])])
        assert update.document_ids() == ["current"]
        assert index.document_ids() == ["retired"]
        assert index.search("replacement") == ()

        index.apply_update(update)
        assert index.document_ids() == ["current"]
        assert index.search("previous") == ()
        assert index.search("replacement")[0].document == "current"
        with pytest.raises(RemeEngineError) as reused:
            index.apply_update(update)
        assert reused.value.code == "INVALID_STATE"


def test_document_keys_accept_the_full_utf8_byte_range_across_operations():
    # A workspace path can occupy 4096 bytes before a line identifier is appended.
    path = "é" * 2048
    with RemeIndex() as index:
        for extra in range(33):
            key = path + "x" * extra
            index.upsert(key, "sample")
            (hit,) = index.search("sample", allowed_documents=[key])
            assert hit.document == key
            with index.empty_like() as restored:
                restored.import_bytes(index.export_documents([key]))
                assert restored.document_ids() == [key]
            index.apply_update(index.prepare_update([key], []))
            assert index.document_ids() == []


def test_document_key_and_stopword_limits_are_independent():
    word = "é" * 2048
    with RemeIndex(stopwords=[word]) as index:
        oversized = word + "x" * 33
        with pytest.raises(RemeEngineError):
            index.upsert(oversized, "sample")
        with pytest.raises(RemeEngineError):
            index.search("sample", allowed_documents=[oversized])
        with pytest.raises(RemeEngineError):
            index.export_documents([oversized])
        with pytest.raises(RemeEngineError):
            index.prepare_update([oversized], [])
    with pytest.raises(RemeEngineError):
        RemeIndex(stopwords=[word + "x"])


@pytest.mark.parametrize("invalid", ["", "b\0c"])
def test_document_batches_reject_invalid_keys_without_changing_the_index(invalid):
    with RemeIndex() as index:
        index.upsert("a", "sample")
        before = index.export_bytes()
        keys = ("a", invalid)
        with pytest.raises(RemeEngineError) as search:
            index.search("sample", allowed_documents=keys)
        with pytest.raises(RemeEngineError) as export:
            index.export_documents(keys)
        with pytest.raises(RemeEngineError) as update:
            index.prepare_update(keys, [])
        assert search.value.code == export.value.code == update.value.code == "INVALID_CONFIG"
        assert index.export_bytes() == before


def test_stopword_limits_apply_before_deduplication_and_after_normalization():
    # 32768 words of 32 bytes each exactly fill the 1 MiB budget.
    words = ["x" * 32] * 32768
    with RemeIndex(stopwords=words) as index:
        assert not index.is_indexable(words[0])
    with pytest.raises(RemeEngineError):
        RemeIndex(stopwords=["x"] * 32769)
    words[-1] += "x"
    with pytest.raises(RemeEngineError):
        RemeIndex(stopwords=words)
    # Lowercasing U+0130 expands each two-byte code point to three UTF-8 bytes.
    with pytest.raises(RemeEngineError) as error:
        RemeIndex(stopwords=["İ" * 2048], lowercase=True)
    assert error.value.code == "LIMIT_EXCEEDED"
