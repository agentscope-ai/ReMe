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


@pytest.mark.parametrize("b", [0.0, 0.75, 0.09274584338014791, 1.0])
def test_scores_after_updates_filtering_and_snapshot_restore(b):
    """Score the source texts directly so the oracle is independent of native postings."""
    from math import log1p

    corpus = {
        "short": "cache",
        "frequent": "cache cache cache\npage",
        "long": "cache page page page page page page page",
        "rare": "evict\npage\ncache",
        "tie-b": "evict page",
        "tie-a": "evict page",
    }
    options = {"b": b, "index_limits": {"max_lines_per_hit": 2}}

    def check(index):
        lengths = {key: len(text.split()) for key, text in corpus.items()}
        mean = sum(lengths.values()) / len(lengths)
        for query, allowed, limit in [
            ("CACHE cache", None, 3),
            ("cache evict page", None, 10),
            ("evict", ["tie-b", "tie-a", "missing"], 1),
            ("page", ["rare", "frequent"], 3),
            ("missing", None, 1),
        ]:
            terms = set(query.lower().split())
            scores = {}
            for key, text in corpus.items():
                if allowed is not None and key not in allowed:
                    continue
                score = 0
                for term in terms:
                    df = sum(term in doc.split() for doc in corpus.values())
                    tf = text.split().count(term)
                    idf = log1p((len(corpus) - df + 0.5) / (df + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (1 - b + b * lengths[key] / mean))
                if score:
                    scores[key] = score
            keys = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
            hits = index.search(query, limit, allowed_documents=allowed)
            assert [hit.document for hit in hits] == keys
            for hit in hits:
                assert hit.score == pytest.approx(scores[hit.document], rel=1e-12)
                lines = [
                    number
                    for number, line in enumerate(corpus[hit.document].splitlines(), 1)
                    if terms.intersection(line.split())
                ]
                assert hit.lines == tuple(lines[:2])
                assert hit.lines_truncated == (len(lines) > 2)

    with RemeIndex(**options) as index, RemeIndex(**options) as restored:
        for key, text in corpus.items():
            index.upsert(key, text)
        check(index)
        corpus["rare"] = "page\ncache\nevict\npage"
        index.upsert("rare", corpus["rare"])
        del corpus["long"]
        index.delete("long")
        check(index)
        restored.import_bytes(index.export_bytes())
        check(restored)


@pytest.mark.parametrize("tokenizer", ["jieba", "regex"])
def test_mixed_language_hits_exclude_unrelated_notes(tokenizer):
    with RemeIndex(tokenizer=tokenizer, stopwords=["the"]) as index:
        index.upsert("bridge", "南京市长江大桥\nHTTPServer")
        index.upsert("code", "HTTPServer\nthe")
        index.upsert("food", "宫保鸡丁")
        assert [hit.document for hit in index.search("长江大桥")] == ["bridge"]
        assert {hit.document: hit.lines for hit in index.search("server")} == {"code": (1,), "bridge": (2,)}
        assert index.search("the") == ()


def test_positional_ranking_and_evidence_match_exhaustive_windows():
    import math
    import random

    randomizer = random.Random(29)
    terms = ("sqlite", "rollback", "cache")
    files = {
        f"doc-{n}": [[word for word in terms if randomizer.random() < 0.18] + ["body"] for _ in range(30)]
        for n in range(15)
    }
    weight = {
        term: math.floor(math.log1p((len(files) + 0.5 - df) / (df + 0.5)) * 1_000_000_000 + 0.5)
        for term in terms
        if (df := sum(any(term in line for line in text) for text in files.values()))
    }
    with RemeIndex(index_limits={"max_lines_per_hit": 3}) as index:
        for name, lines in files.items():
            index.upsert(name, "\n".join(" ".join(line) for line in lines))
        query = "sqlite rollback cache"
        scores = {hit.document: hit.score for hit in index.search(query, 15)}
        allowed = list(files)[::2]
        threshold = sorted(scores.values())[4]
        for width in (1, 4, 8, 80):
            expected = {}
            evidence_by_line = {}
            for name in allowed:
                if scores[name] < threshold:
                    continue
                lines = files[name]
                evidence = {}
                for start in range(len(lines)):
                    window = lines[start : start + width]
                    coverage = sum(value for word, value in weight.items() if any(word in line for line in window))
                    for number, line in enumerate(window, start + 1):
                        if any(word in line for word in terms):
                            evidence[number] = max(evidence.get(number, 0), coverage)
                evidence_by_line[name] = evidence
                expected[name] = max(evidence.values()), sorted(evidence, key=lambda n: (-evidence[n], n))
            hits = index.search(query, 4, window_lines=width, min_score=threshold, allowed_documents=allowed)
            assert [h.document for h in hits] == sorted(
                expected, key=lambda name: (-expected[name][0], -scores[name], name)
            )[:4]
            for hit in hits:
                best, lines = expected[hit.document]
                assert hit.coverage == best / 1_000_000_000
                assert len(hit.lines) == min(3, len(lines))
                # Ties reserve one occurrence per distinct term in the strongest window.
                assert {n for n in hit.lines} <= set(lines)
                assert [evidence_by_line[hit.document][n] for n in hit.lines] == [
                    evidence_by_line[hit.document][n] for n in lines[:3]
                ]
                assert hit.lines_truncated == (len(lines) > 3)


def test_capped_evidence_shows_both_terms_among_repetitions():
    with RemeIndex(index_limits={"max_lines_per_hit": 2}) as index:
        index.upsert("note", "sqlite\n" * 7 + "rollback")
        (hit,) = index.search("sqlite rollback", window_lines=8)
        assert hit.lines_truncated
        assert set(hit.lines) == {7, 8}
