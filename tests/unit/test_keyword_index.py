"""Public ranking, lifecycle and durability contracts of the Rust BM25 adapter."""

from pathlib import Path

import pytest
import pytest_asyncio

from reme.components.file_system import CallScope
from reme.components.index.keyword import BM25Index


def uri(key):
    return f"remefs://notes/{key}.md"


async def write_notes(index, docs):
    for key, content in docs.items():
        (Path("notes") / f"{key}.md").write_text(content, encoding="utf-8")
    await index.reconcile()


async def scores(index, query, limit=3, keys=None):
    scope = index.source_scope if keys is None else CallScope([uri(key) for key in keys])
    hits = await index.ranked_files(query, limit, scope=scope)
    return {Path(hit.path).stem: hit.score for hit in hits}


@pytest_asyncio.fixture
async def index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("notes").mkdir()
    async with BM25Index(source_dirs=["remefs://notes"]) as index:
        yield index


@pytest.mark.asyncio
async def test_retrieve_empty_or_unknown_query(index):
    """Empty queries and out-of-vocab queries both return {}."""
    await write_notes(index, {"d1": "hello world"})
    assert await scores(index, "", limit=3) == {}
    assert await scores(index, "zzzunknownxyz", limit=3) == {}


@pytest.mark.asyncio
async def test_retrieve_limit_caps_results(index):
    """retrieve honours `limit`."""
    await write_notes(index, {f"d{i}": f"python lang {i}" for i in range(10)})
    assert len(await scores(index, "python", limit=3)) == 3
    assert len(await scores(index, "python", limit=5)) == 5
    # limit greater than matches: bounded by positive matches.
    assert len(await scores(index, "python", limit=99)) == 10


@pytest.mark.asyncio
async def test_retrieve_score_ordering_by_tf(index):
    """A doc with higher term frequency for the query token outranks others."""
    await write_notes(
        index,
        {
            "high": "python python python",
            "mid": "python python other",
            "low": "python alpha beta",
        },
    )
    results = await scores(index, "python", limit=3)
    assert list(results.keys()) == ["high", "mid", "low"]
    values = list(results.values())
    assert values[0] >= values[1] >= values[2]


@pytest.mark.asyncio
async def test_filtered_scoring_preserves_global_bm25_scores(index):
    """Selected-document scoring filters results without redefining the corpus."""
    await write_notes(
        index,
        {
            "high": "python python python",
            "mid": "python python other",
            "low": "python alpha beta",
            "unrelated": "java only",
        },
    )

    global_scores = await scores(index, "python", limit=4)
    selected = await scores(index, "python", 4, {"mid", "low", "unrelated", "missing"})
    filtered = await scores(index, "python", 1, {"mid", "low", "unrelated"})

    assert selected == {"mid": global_scores["mid"], "low": global_scores["low"]}
    assert filtered == {"mid": global_scores["mid"]}


@pytest.mark.asyncio
async def test_retrieve_idf_favours_rare_terms(index):
    """In a query of {common, rare}, the doc containing the rare term wins."""
    # 'common' appears everywhere → low IDF.
    # 'rare' appears in only one doc → high IDF.
    docs = {f"d{i}": "common filler text" for i in range(10)}
    docs["target"] = "common rare term"
    await write_notes(index, docs)

    results = await scores(index, "common rare", limit=3)
    assert next(iter(results)) == "target"


@pytest.mark.asyncio
async def test_retrieve_length_normalization(index):
    """With b=0.75 (default), a much longer doc with same tf scores lower."""
    await write_notes(
        index,
        {
            "short": "python",
            "long": "python " + " ".join(f"w{i}" for i in range(50)),
        },
    )
    results = await scores(index, "python", limit=2)
    assert results["short"] > results["long"]


@pytest.mark.asyncio
async def test_retrieve_duplicate_query_tokens_dont_double_count(index):
    """Repeating the same query token should not boost its contribution."""
    await write_notes(index, {"d1": "python rocks"})
    once = await scores(index, "python", limit=1)
    many = await scores(index, "python python python", limit=1)
    assert once["d1"] == many["d1"]


# --------------------------------------------------------------------------- #
# Chinese / English / mixed-language behaviour (focus)                        #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_chinese_only_corpus(index):
    """The default regex tokenizer indexes Chinese characters and mixed words."""
    await write_notes(
        index,
        {
            "d1": "我爱北京天安门",
            "d2": "北京是中国的首都",
            "d3": "上海的天气很好",
        },
    )
    assert set(await scores(index, "北")) == {"d1", "d2"}

    # Query "北京" → two tokens, both d1 and d2 match; d3 does not.
    results = await scores(index, "北京", limit=3)
    assert set(results) == {"d1", "d2"}


@pytest.mark.asyncio
async def test_english_queries_are_case_insensitive_and_index_single_letters(index):
    """English words are lowercased including single letters."""
    await write_notes(
        index,
        {"d1": "I love Beijing Python Programming Language", "d2": "Java Programming Language"},
    )
    assert set(await scores(index, "I", limit=1)) == {"d1"}
    r_upper = await scores(index, "PYTHON", limit=2)
    r_lower = await scores(index, "python", limit=2)
    assert r_upper == r_lower
    assert "d1" in r_upper


@pytest.mark.asyncio
async def test_mixed_documents_support_chinese_and_english_queries(index):
    """The same mixed-language corpus supports either query language."""
    await write_notes(
        index,
        {"d1": "Python 是一种编程语言", "d2": "Java 编程语言", "d3": "Python 数据分析"},
    )
    assert set(await scores(index, "编程语言", limit=3)) == {"d1", "d2"}
    assert set(await scores(index, "python", limit=3)) == {"d1", "d3"}


@pytest.mark.asyncio
async def test_mixed_query_combines_chinese_and_english_signal(index):
    """A query mixing English and Chinese aggregates IDF×tf contributions."""
    await write_notes(
        index,
        {
            "py_cn": "Python 编程",  # matches both 'python' and '编','程'
            "py_only": "Python tutorial",  # matches only 'python'
            "cn_only": "编程入门",  # matches only '编','程'
            # Avoid Chinese chars that the query splits into ('编','程') — '教程' would
            # leak '程' into 'other' and pollute IDF, so use unrelated chars only.
            "other": "Java 教学",
        },
    )
    results = await scores(index, "Python 编程", limit=4)
    # py_cn should rank highest because it matches both branches.
    assert next(iter(results)) == "py_cn"
    # 'other' should not appear.
    assert "other" not in results
    # Both unimodal matches should still appear.
    assert "py_only" in results and "cn_only" in results


@pytest.mark.asyncio
async def test_mixed_tokens_preserve_digits_and_ignore_punctuation(index):
    """Alphanumeric words remain whole, Chinese characters split and punctuation is ignored."""
    await write_notes(
        index,
        {"d1": "iPhone15 Pro，售价 9999 元！", "d2": "Android 旗舰 999 元。"},
    )
    assert list(await scores(index, "iphone15", limit=2)) == ["d1"]
    assert set(await scores(index, "元", limit=2)) == {"d1", "d2"}


@pytest.mark.asyncio
async def test_mutations_snapshot_roundtrip_and_clear(index):
    await write_notes(index, {"old": "red dog", "keep": "green cat", "empty": "!!"})
    assert index.document_ids == {uri("old"), uri("keep")}
    await write_notes(index, {"old": "blue bird"})
    assert await scores(index, "red") == {}
    Path("notes/old.md").unlink()
    await index.reconcile()
    await index.close()
    await index.start()
    assert index.document_ids == {uri("keep")}
    assert set(await scores(index, "green")) == {"keep"}
    await index.rebuild()
    assert index.document_ids == {uri("keep")}
    await index.clear()
    assert index.document_ids == set()
    async with index.file_system.files(scope=index.snapshot.scope) as files:
        assert await files.exists(index.snapshot.head) is None


@pytest.mark.asyncio
async def test_candidate_scoring_can_exceed_one_thousand_live_documents(index):
    docs = {f"doc-{i}": "shared keyword" for i in range(1100)}
    await write_notes(index, docs)
    result = await scores(index, "keyword", 100_000)
    assert result.keys() == docs.keys()


@pytest.mark.asyncio
async def test_reload_keeps_in_flight_query_on_its_snapshot(index, monkeypatch):
    import asyncio

    await write_notes(index, {"bird": "kingfisher"})
    started, resume = asyncio.Event(), asyncio.Event()
    to_thread = asyncio.to_thread

    async def pause_search(fn, *args, **kwargs):
        if getattr(fn, "__name__", None) == "rank":
            started.set()
            await resume.wait()
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", pause_search)
    query = asyncio.create_task(scores(index, "kingfisher"))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            await index.load()
    finally:
        resume.set()
    assert list(await query) == ["bird"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tokenizer", ["regex", "jieba"])
async def test_native_tokenization_and_stopword_policy(tmp_path, monkeypatch, tokenizer):
    monkeypatch.chdir(tmp_path)
    Path("notes").mkdir()
    async with BM25Index(source_dirs=["remefs://notes"], tokenizer=tokenizer, stopwords=["skipword"]) as index:
        await write_notes(index, {"doc": "skipword amberbird 中文检索"})
        assert await scores(index, "skipword", 1) == {}
        assert list(await scores(index, "amberbird", 1)) == ["doc"]
