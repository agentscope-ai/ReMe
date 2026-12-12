"""Independently refreshed indexes share source versions and enforce the same file scope."""

from unittest.mock import patch
import pytest
from reme import Application
from reme.config import resolve_app_config
from reme.components.index.source import SourceDocument


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_index_versions_filters_and_rebuild(tmp_path, storage):
    config = resolve_app_config(config="default", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
    config["components"]["storage"] = {"local": {"backend": storage}}
    async with Application(**config) as app:
        indexes = [app.context.components[kind]["default"] for kind in ("keyword_index", "tag_index", "file_graph")]
        for index in indexes:
            await index._stop_refresh()
            index._subscribe()
        notes = {
            "a": "---\nmemory_tags: [Travel, Work]\n---\nheron [[daily/b.md]] [[../outside]]",
            "b": "---\nmemory_tags: [travel]\n---\nheron [a](a.md)",
            "c": "heron",
        }
        for name, note in notes.items():
            assert (await app.run_job("reme_write", path=f"remefs://daily/{name}.md", content=note)).success
        with patch.object(SourceDocument, "parse", wraps=SourceDocument.parse) as parse:
            for index in indexes:
                await index.rebuild()
            assert parse.call_count == 3

        async def paths(**opts):
            result = await app.run_job("search", **opts)
            assert result.success, result
            return [r["path"] for r in result.answer["items"]]

        assert await paths(tags=["Work", "travel"]) == ["daily/a.md", "daily/b.md"]
        assert await paths(tags=["Work", "travel"], tag_match="all") == ["daily/a.md"]
        assert await paths(tags=["Travel"], path="daily/b.md") == ["daily/b.md"]
        assert not (await app.run_job("search", query="heron", page=1)).success
        assert not (await app.run_job("search", query="heron", start_date="2026-01-01")).success
        graph = await app.run_job("traverse", path="daily/b.md", direction="backward")
        assert graph.success and all(edge["target"] == "daily/b.md" for edge in graph.metadata["graph"]["edges"])
        await app.run_job(
            "reme_write", path="remefs://daily/a.md", content="---\nmemory_tags: [new]\n---\nredwing", mode="replace"
        )
        await indexes[0].flush_pending()
        assert (await app.run_job("search", query="redwing")).metadata["results"]
        assert await paths(tags=["new"]) == []
        await indexes[1].flush_pending()
        assert await paths(tags=["new"]) == ["daily/a.md"]


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_paged_indexes_survive_interrupted_commit_and_restore_incrementally(tmp_path, storage, monkeypatch):
    from unittest.mock import AsyncMock

    from reme.components.file_system.runtime.files import ScopedFileOps
    from reme.components.index.base import BaseIndex
    from reme.components.index.snapshot import bucket_for
    from reme.schema.file_system import FileSystemError

    config = resolve_app_config(config="default", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
    config["components"]["storage"] = {"local": {"backend": storage}}
    config["components"]["file_system"]["default"]["limits"] = {
        "max_file_bytes": 1024,
        "max_total_read_bytes": 1024,
        "max_total_write_bytes": 1024,
        "max_entries": 8,
    }
    kinds = ("tag_index", "file_graph")
    from reme.schema.file_path import RemePath

    rel = "daily/笔记.md"
    uri = str(RemePath.from_relative(rel))
    old_note = "---\nmemory_tags: [original]\n---\n" + "\n".join(f"[[daily/target{n}.md]]" for n in range(36))

    # Drive publication explicitly, including while the second application is starting.
    monkeypatch.setattr(BaseIndex, "_refresh_loop", AsyncMock(return_value=None))

    def indexes(app):
        return tuple(app.context.components[kind]["default"] for kind in kinds)

    async with Application(**config) as app:
        tag, graph = indexes(app)
        for path, note in [(f"remefs://daily/{n}.md", "other") for n in range(28)] + [(uri, old_note)]:
            assert (await app.run_job("reme_write", path=path, content=note)).success
        for index in (tag, graph):
            await index.rebuild()
            assert len(index.snapshot.manifest_pages) > 1
        assert len(graph.snapshot.buckets[bucket_for(uri)]) > 1
        assert await tag.tags_for_path(rel) == ["original"]
        assert len(await graph.get_outlinks(rel, "all")) == 36

        result = await app.run_job("reme_write", path=uri, content="---\nmemory_tags: [new]\n---\nnew", mode="replace")
        assert result.success
        write_bytes = ScopedFileOps.write_bytes
        originals = {index: index.snapshot.buckets.copy() for index in (tag, graph)}
        heads = {index.snapshot.head for index in (tag, graph)}

        async def interrupt(files, path, data, **kwargs):
            if path in heads:
                raise FileSystemError("interrupted", "interrupted before head commit")
            return await write_bytes(files, path, data, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "write_bytes", interrupt)
            for index in (tag, graph):
                with pytest.raises(FileSystemError, match="interrupted"):
                    await index.flush_pending()
                assert index.snapshot.buckets == originals[index]
        assert await tag.tags_for_path(rel) == ["original"]
        assert len(await graph.get_outlinks(rel, "all")) == 36

    async with Application(**config) as app:
        tag, graph = indexes(app)
        assert await tag.tags_for_path(rel) == ["original"]
        assert len(await graph.get_outlinks(rel, "all")) == 36
        for index, previous in zip((tag, graph), originals.values(), strict=True):
            await index.flush_pending()
            assert {key for key in previous if previous[key] != index.snapshot.buckets[key]} == {bucket_for(uri)}
            store = index.snapshot
            live = store.manifest_pages.union(*store.buckets.values())
            async with index.file_system.files(scope=store.scope) as files:
                assert (await files.stat(store.head)).size == 32
                assert {info.path.name[:-4] async for info in files.iterdir(store.parts, maintenance=True)} == live
        assert await tag.tags_for_path(rel) == ["new"]
        assert not await graph.get_outlinks(rel, "all")
        assert (await app.run_job("reme_shell", cmd=f"rm {uri}")).success
        for index in (tag, graph):
            await index.flush_pending()
            assert uri not in index.sources
        assert not await tag.paths_for_tags(["new"])
        assert not await graph.get_nodes([rel])
