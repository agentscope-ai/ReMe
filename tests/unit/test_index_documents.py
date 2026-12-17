"""Markdown documents, change propagation and consistent index queries."""

import asyncio
from unittest.mock import patch

import pytest

from reme import Application
from reme.components.file_system import CallScope
from reme.components.index.markdown import file_links, frontmatter
from reme.config import resolve_app_config
from reme.schema.shell import WriteRequest


def test_markdown_tokens_and_document_paths():
    text = r"""
[A](a.md) [same][id] [B][id] [C](remefs://daily/c.md#part)
[[daily/a]] [[../digest/d#标题|描述]] [[./e]] [[remefs://daily/f.md]]
[G](g%20h.md "title") [H](h) [[i]] ![[daily/j]]
[label [[daily/nested]]](a.md) <!-- [[daily/comment]] -->
\[[daily/escaped]] ![image](picture.md) [[daily/photo.png]] [[#heading]]
[outside](../../x.md) [[../../outside]] [outside](https://example.com/a.md)
[bad](remefs://daily/%2F.md) [bad](%2e%2e/%2e%2e/y.md)

[id]: ../digest/b.md#target
"""
    text += "\n\x60[[daily/inline]]\x60\n\n~~~\n[[daily/fenced]]\n~~~\n\n    [[daily/indent]]\n"
    links = file_links(text, "daily/source.md")
    assert {(link.target_path, link.target_anchor) for link in links} == {
        ("daily/a.md", None),
        ("digest/b.md", "target"),
        ("daily/c.md", "part"),
        ("digest/d.md", "标题"),
        ("daily/e.md", None),
        ("daily/f.md", None),
        ("daily/g h.md", None),
        ("daily/h.md", None),
        ("daily/i.md", None),
        ("daily/j.md", None),
    }
    assert len(links) == 10
    assert file_links("[note][id]\n\n[id]: other.md", "daily/a.md")[0].target_path == "daily/other.md"


@pytest.mark.parametrize("invalid", ["123", "2026-12-13", "2026-02-30", "[first]"])
def test_invalid_name_preserves_independent_fields(invalid):
    fields, body = frontmatter(f"---\nname: {invalid}\ndescription: good\nmemory_tags: [AI]\n---\nbody")
    assert fields.name == "" and fields.description == "good"
    assert fields.model_extra["memory_tags"] == ["AI"] and body.strip() == "body"


def config_for(tmp_path, storage="local", *, automatic=False):
    config = resolve_app_config(
        config="file_system", workspace_dir=str(tmp_path), log_config=False, log_to_file=False, enable_logo=False
    )
    config["components"]["storage"] = {"local": {"backend": storage}}
    if not automatic:
        for name in ("refresh_indexes", "reconcile_indexes"):
            config["jobs"].pop(name)
    return config


def indexes(app):
    return [app.context.components[k]["default"] for k in ("keyword_index", "tag_index", "file_graph")]


async def write(app, path, content):
    fs = app.context.components["file_system"]["default"]
    uri = f"remefs://{path}"
    scope = CallScope(read_paths=[uri], write_paths=[uri])
    await fs.write(WriteRequest(path=uri, content=content, mode="replace"), scope=scope)


@pytest.mark.asyncio
async def test_invalid_yaml_scalar_cannot_break_publication(tmp_path):
    config = config_for(tmp_path)
    async with Application(**config) as app:
        await write(app, "daily/a.md", '---\nmemory_tags: ["bad\\uD800", red]\n---\n[[b]]')
        await write(app, "daily/b.md", "---\nmemory_tags: [blue]\n---\nkingfisher")
        for index in indexes(app):
            await index.refresh()
    async with Application(**config) as app:
        _, tags, graph = indexes(app)
        assert await tags.tags_for_path("daily/a.md") == ["red"]
        assert await tags.tags_for_path("daily/b.md") == ["blue"]
        assert (await graph.get_outlinks("daily/a.md"))[0].target_path == "daily/b.md"


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_stale_top_results_do_not_hide_live_files(tmp_path, storage):
    async with Application(**config_for(tmp_path, storage)) as app:
        for name, count in (("a", 16), ("b", 8), ("c", 1)):
            await write(app, f"daily/{name}.md", "---\nmemory_tags: [red]\n---\n" + "kingfisher " * count)
        keyword, tags, _ = indexes(app)
        await keyword.refresh()
        await tags.refresh()
        assert (await app.run_job("shell", cmd="rm remefs://daily/a.md")).success
        await write(app, "daily/b.md", "new content")
        for filters in ({}, {"tags": ["red"]}):
            result = await app.run_job("search", query="kingfisher", limit=1, **filters)
            assert result.success, result
            assert [hit["path"] for hit in result.metadata["results"]] == ["remefs://daily/c.md"]


@pytest.mark.asyncio
async def test_corpus_limit_in_same_bucket_does_not_publish_partial_snapshot(tmp_path):
    from reme_engine import RemeEngineError

    from reme.components.index.snapshot import bucket_for

    config = config_for(tmp_path)
    config["components"]["keyword_index"]["default"]["max_documents"] = 1
    async with Application(**config) as app:
        keyword = indexes(app)[0]
        await write(app, "daily/old.md", "original")
        await keyword.refresh()
        version = keyword.snapshot.version
        bucket = bucket_for("remefs://daily/a.md")
        other = next(f"daily/{n}.md" for n in range(4096) if bucket_for(f"remefs://daily/{n}.md") == bucket)
        assert (await app.run_job("shell", cmd="rm remefs://daily/old.md")).success
        await write(app, "daily/a.md", "kingfisher")
        await write(app, other, "robin")
        with pytest.raises(RemeEngineError, match="documents"):
            await keyword.refresh()
        assert keyword.snapshot.version == version
        assert keyword.document_ids == {"remefs://daily/old.md"}
        assert (await app.run_job("shell", cmd=f"rm remefs://{other}")).success
        await keyword.refresh()
        assert keyword.document_ids == {"remefs://daily/a.md"}


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_metadata_only_and_mixed_generations(tmp_path, storage):
    conf = config_for(tmp_path, storage)
    async with Application(**conf) as app:
        body = "kingfisher [[daily/b]]"
        await write(app, "daily/a.md", "---\nmemory_tags: [red]\n---\n" + body)
        for index in indexes(app):
            await index.refresh()
    async with Application(**conf) as app:
        keyword, tags, graph = indexes(app)
        await write(app, "daily/a.md", "---\nname: 123\nmemory_tags: [blue]\n---\n" + body)
        with (
            patch("reme.components.index.keyword.bm25.index_source") as tokenize,
            patch("reme.components.index.graph.local.file_links") as links,
        ):
            await keyword.refresh()
            stale = await app.run_job("search", query="kingfisher", tags=["red"])
            assert stale.success and not stale.metadata["results"]
            assert not (await app.run_job("search", tags=["red"])).answer["items"]
            await tags.refresh()
            await graph.refresh()
            tokenize.assert_not_called()
            links.assert_not_called()
        assert (await graph.get_outlinks("daily/a.md", "all"))[0].target_path == "daily/b.md"
        assert (await graph.get_nodes(["daily/a.md"]))[0].front_matter.model_extra["memory_tags"] == ["blue"]
        result = await app.run_job("search", query="kingfisher", tags=["blue"])
        assert result.metadata["results"][0]["passages"][0]["matched_lines"] == [5]
    async with Application(**conf) as app:
        result = await app.run_job("search", query="kingfisher", tags=["blue"])
        assert result.metadata["results"][0]["passages"][0]["matched_lines"] == [5]


@pytest.mark.asyncio
async def test_short_links_follow_visible_targets_and_moves(tmp_path):
    async with Application(**config_for(tmp_path)) as app:
        graph = indexes(app)[2]
        await write(app, "daily/a.md", "[[b#part]]")
        await write(app, "digest/b.md", "target")
        await graph.refresh()

        async def targets(**options):
            result = await app.run_job("traverse", path="daily/a.md", direction="forward", **options)
            assert result.success, result
            return [e["target"] for e in result.metadata["graph"]["edges"]]

        assert await targets() == ["digest/b.md"]
        assert (await graph.get_inlinks("digest/b.md"))[0].target_anchor == "part"
        assert (await app.run_job("shell", cmd="mkdir -p remefs://digest/nested")).success
        await write(app, "digest/nested/b.md", "conflict")
        await graph.refresh()
        assert not await targets()
        assert await targets(_allowed_paths=[str(tmp_path / "daily"), str(tmp_path / "digest/b.md")]) == ["digest/b.md"]
        await write(app, "daily/b.md", "nearest")
        await graph.refresh()
        assert await targets() == ["daily/b.md"]
        assert not await graph.get_inlinks("digest/b.md")
        assert (await app.run_job("shell", cmd="mv remefs://daily/b.md remefs://daily/c.md")).success
        await graph.refresh()
        assert not await targets()
        assert (await app.run_job("shell", cmd="rm remefs://digest/nested/b.md")).success
        await graph.refresh()
        assert await targets() == ["digest/b.md"]


@pytest.mark.asyncio
async def test_scoped_graph_filters_literal_and_short_links_in_both_directions(tmp_path):
    from reme.components.file_system import CallScope

    async with Application(**config_for(tmp_path)) as app:
        graph = indexes(app)[2]
        await write(app, "daily/a.md", "[b](../digest/b.md) [[c]]")
        await write(app, "digest/b.md", "[[daily/a]]")
        await write(app, "digest/c.md", "[a](../daily/a.md)")
        await graph.refresh()
        scope = CallScope(read_paths=["remefs://daily"])
        assert not await graph.get_inlinks("daily/a.md", readable=scope)
        assert not await graph.get_outlinks("daily/a.md", readable=scope)
        nodes = await graph.get_nodes(readable=scope)
        assert [node.path for node in nodes] == ["daily/a.md"]
        assert [link.target_path for link in nodes[0].links] == ["daily/c.md"]
        assert len(await graph.get_inlinks("daily/a.md")) == 2


@pytest.mark.asyncio
async def test_studio_wiki_lookup_matches_scoped_traversal(tmp_path):
    config = config_for(tmp_path)
    config["jobs"]["resolve_wikilink"] = resolve_app_config(config="studio")["jobs"]["resolve_wikilink"]
    async with Application(**config) as app:
        graph = indexes(app)[2]
        await write(app, "daily/a.md", "[[b]]")
        await write(app, "digest/b.md", "visible")
        await graph.refresh()

        async def lookup(target="b", **kwargs):
            return await app.run_job("resolve_wikilink", source="remefs://daily/a.md", target=target, **kwargs)

        assert (await lookup()).answer == {"path": "remefs://digest/b.md", "ambiguous": False}
        assert (await lookup("remefs://daily/a%20b")).answer["path"] == "remefs://daily/a%20b.md"
        assert not (await lookup("../../escape")).success
        assert not (await lookup("digest/b.md", _allowed_paths=["daily"])).success
        assert not (await lookup(_allowed_paths=["digest"])).success
        assert (await app.run_job("shell", cmd="mkdir remefs://digest/sub")).success
        await write(app, "digest/sub/b.md", "also visible")
        await graph.refresh()
        assert (await lookup()).answer == {"path": None, "ambiguous": True}
        assert (await lookup(_allowed_paths=["daily", "digest/b.md"])).answer["path"] == "remefs://digest/b.md"


@pytest.mark.asyncio
async def test_isolate_bad_document_and_retry_on_reconcile(tmp_path):
    async with Application(**config_for(tmp_path)) as app:
        bad = "remefs://daily/bad.md"
        good = "remefs://daily/good.md"
        await write(app, "daily/bad.md", "[[daily/good]]")
        await write(app, "daily/good.md", "[[daily/bad]]")
        keyword, tags, graph = indexes(app)

        def fail_one(body, path, **kwargs):
            if path.endswith("bad.md"):
                raise AttributeError("invalid link token")
            return file_links(body, path, **kwargs)

        with patch("reme.components.index.graph.local.file_links", side_effect=fail_one):
            for index in (keyword, tags, graph):
                await index.refresh()
        assert bad in keyword.sources and bad in tags.sources
        assert good in graph.sources and bad not in graph.sources
        await graph.reconcile()
        assert (await graph.get_outlinks("daily/bad.md"))[0].target_path == "daily/good.md"
        (tmp_path / "daily/bad.md").write_bytes(b"\xff\xfe\x00")
        await write(app, "daily/good.md", "---\nmemory_tags: [bird]\n---\nheron")
        for index in indexes(app):
            await index.reconcile()
            assert bad not in index.sources and good in index.sources
        assert (await app.run_job("search", query="heron", tags=["bird"])).metadata["results"]


@pytest.mark.asyncio
async def test_share_scan_debounce_and_detect_external_changes(tmp_path, monkeypatch):
    from reme.components.index.base import BaseIndex
    from reme.components.index.source import SourceDocument

    scans = []
    original = BaseIndex._sources

    async def scan(self):
        scans.append(self.component_type)
        async for info in original(self):
            yield info

    monkeypatch.setattr(BaseIndex, "_sources", scan)
    config = config_for(tmp_path, automatic=True)
    config["jobs"]["refresh_indexes"]["cron"] = "0 0 1 1 *"
    config["jobs"]["reconcile_indexes"]["cron"] = "0 0 1 1 *"
    async with Application(**config) as app:
        async with asyncio.timeout(5):
            while not all(index.source_snapshot_valid for index in indexes(app)):
                await asyncio.sleep(0.01)
        assert scans == ["keyword_index"]
        scans.clear()
        uri = "remefs://daily/auto.md"
        with patch.object(SourceDocument, "parse", wraps=SourceDocument.parse) as parse:
            for name in ("red", "blue", "green"):
                await write(app, "daily/auto.md", f"---\nmemory_tags: [{name}]\n---\nheron")
            async with asyncio.timeout(5):
                while not all(uri in index.sources for index in indexes(app)):
                    await asyncio.sleep(0.02)
            assert parse.call_count == 1 and not scans
        assert (await app.run_job("search", query="heron", tags=["green"])).metadata["results"]
        (tmp_path / "daily/auto.md").write_text("---\nmemory_tags: [black]\n---\nrobin [[daily/other]]")
        assert (await app.run_job("reconcile_indexes")).success
        assert scans == ["keyword_index"]
        assert (await app.run_job("search", query="robin", tags=["black"])).metadata["results"]
        graph = indexes(app)[2]
        assert (await graph.get_outlinks("daily/auto.md", "all"))[0].target_path == "daily/other.md"


@pytest.mark.asyncio
async def test_cold_scan_shares_documents_without_retaining_them_in_the_reader(tmp_path):
    from reme.components.index.source import SourceDocument

    app = Application(**config_for(tmp_path, automatic=True))
    app.context.schedule_cron = False
    async with app:
        for name in ("a", "b", "c"):
            await write(app, f"daily/{name}.md", f"---\nmemory_tags: [bird]\n---\nheron {name}")
        reader = indexes(app)[0].source_reader
        with patch.object(SourceDocument, "parse", wraps=SourceDocument.parse) as parse:
            assert (await app.run_job("reconcile_indexes")).success
            assert (await app.run_job("refresh_indexes")).success
            assert parse.call_count == 3
        assert not reader.cache
        assert all(len(index.sources) == 3 for index in indexes(app))


@pytest.mark.asyncio
async def test_initial_refresh_keeps_queued_paths_for_a_fresh_version_check(tmp_path, monkeypatch):
    config = config_for(tmp_path, automatic=True)
    config["jobs"]["reconcile_indexes"]["enabled"] = False
    app = Application(**config)
    app.context.schedule_cron = False
    async with app:
        keyword, tags, graph = indexes(app)
        await write(app, "daily/a.md", "---\nmemory_tags: [red]\n---\nold [[daily/old]]")
        refresh = keyword.refresh

        async def edit_after_first_index(**kwargs):
            await refresh(**kwargs)
            (tmp_path / "daily/a.md").write_text("---\nmemory_tags: [blue]\n---\nkingfisher [[daily/new]]")

        with monkeypatch.context() as patcher:
            patcher.setattr(keyword, "refresh", edit_after_first_index)
            assert (await app.run_job("refresh_indexes")).success
        assert (await app.run_job("refresh_indexes")).success
        assert await tags.tags_for_path("daily/a.md") == ["blue"]
        assert [link.target_path for link in await graph.get_outlinks("daily/a.md", "all")] == ["daily/new.md"]
        assert (await app.run_job("search", query="kingfisher", tags=["blue"])).metadata["results"]
        assert all(not index._pending for index in indexes(app))


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [True, False])
async def test_refresh_rechecks_queued_paths_after_shared_scan(tmp_path, monkeypatch, external):
    app = Application(**config_for(tmp_path, automatic=True))
    app.context.schedule_cron = False
    async with asyncio.timeout(5), app:
        keyword, tags, graph = indexes(app)
        assert (await app.run_job("reconcile_indexes")).success
        await write(app, "daily/a.md", "---\nmemory_tags: [red]\n---\nold [[daily/old]]")
        scanned, resume = asyncio.Event(), asyncio.Event()
        reconcile = keyword.reconcile

        async def pause_after_keyword(**kwargs):
            await reconcile(**kwargs)
            scanned.set()
            await resume.wait()

        monkeypatch.setattr(keyword, "reconcile", pause_after_keyword)
        running = asyncio.create_task(app.run_job("reconcile_indexes"))
        await scanned.wait()
        try:
            latest = "---\nmemory_tags: [blue]\n---\nkingfisher [[daily/new]]"
            if external:
                (tmp_path / "daily/a.md").write_text(latest, encoding="utf-8")
            else:
                await write(app, "daily/a.md", latest)
            refresh = asyncio.create_task(app.run_job("refresh_indexes"))
            await asyncio.sleep(0)
            assert not refresh.done()
            assert not (await app.run_job("refresh_indexes")).success
            assert not await tags.tags_for_path("daily/a.md")
        finally:
            resume.set()
        assert (await running).success and (await refresh).success
        assert len({index.sources["remefs://daily/a.md"].version for index in indexes(app)}) == 1
        assert await tags.tags_for_path("daily/a.md") == ["blue"]
        assert [link.target_path for link in await graph.get_outlinks("daily/a.md", "all")] == ["daily/new.md"]
        assert (await app.run_job("search", query="kingfisher", tags=["blue"])).metadata["results"]
        assert all(not index._pending for index in indexes(app))


@pytest.mark.asyncio
async def test_overflow_keeps_unchanged_postings_and_body_edits_reuse_tags(tmp_path):
    from reme.components.index.keyword.lines import index_source

    async with Application(**config_for(tmp_path)) as app:
        keyword, tags, _ = indexes(app)
        keyword.pending_limit = 1
        await write(app, "daily/keep.md", "unmodified")
        await write(app, "daily/a.md", "---\nmemory_tags: [red]\n---\noriginal")
        await keyword.refresh()
        await tags.refresh()
        await write(app, "daily/a.md", "---\nmemory_tags: [red]\n---\nchanged")
        with patch.object(tags, "make_record", wraps=tags.make_record) as make:
            await tags.refresh()
            make.assert_not_called()
        await write(app, "daily/b.md", "new")
        with patch("reme.components.index.keyword.bm25.index_source", wraps=index_source) as tokenize:
            await keyword.refresh()
            assert tokenize.call_count == 2
        assert len(keyword.sources) == 3
        assert (await app.run_job("search", query="changed", tags=["red"])).metadata["results"]


@pytest.mark.asyncio
async def test_changed_link_rules_rebuild_only_graph(tmp_path, monkeypatch):
    config = config_for(tmp_path)
    async with Application(**config) as app:
        await write(app, "daily/a.md", "[[b]]")
        for index in indexes(app):
            await index.refresh()
    monkeypatch.setattr("reme.components.index.graph.local.LINK_PARSER", 99)
    async with Application(**config) as app:
        keyword, tags, graph = indexes(app)
        assert keyword.source_snapshot_valid and tags.source_snapshot_valid
        assert not graph.source_snapshot_valid
        await graph.refresh()
        assert (await graph.get_outlinks("daily/a.md", "all"))[0].target_path == "daily/b.md"
