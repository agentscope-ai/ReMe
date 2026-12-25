"""Query behavior shared by the local tag index and its extensions."""

import pytest

from reme.components.index.tag import LocalTagIndex


@pytest.mark.asyncio
@pytest.mark.parametrize("match_all", [True, False])
async def test_inherited_lookup_uses_custom_tag_aliases(match_all):
    batches = []

    class AliasIndex(LocalTagIndex):
        def normalize_query_tags(self, value):
            batches.append(value)
            return super().normalize_query_tags(["mail" if tag == "inbox" else tag for tag in value])

    index = AliasIndex()
    index.project({"project/a.md": ("mail",), "project/b.md": ("mail", "retry")}, replace=True)
    both = ["project/a.md", "project/b.md"]
    tags = ["inbox", "retry"]
    expected = ["project/b.md"] if match_all else both
    assert await index.paths_for_tags(tags, match_all=match_all) == expected
    assert batches == ([["inbox"], ["retry"]] if match_all else [tags])

    assert await index.paths_for_tags(["inbox", " MAIL ", "inbox"], match_all=match_all) == both
    assert await index.paths_for_tags(["inbox", "💡"], match_all=match_all) == ([] if match_all else both)


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_listed_tags_round_trip_across_casefold_boundary(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    fits, too_long = ("a" * n + "Straße" for n in (57, 58))
    ascii_tag = "b" * 64
    path = "remefs://project/note.md"
    tags = f'{fits}, {too_long}, {ascii_tag}, {ascii_tag}b, "  TWO   Words  "'
    async with make_app(components=components) as app:
        cmd = f"echo '---\nmemory_tags: [{tags}]\n---\nblueberry' > {path}"
        assert (await app.run_job("shell", cmd=cmd)).success
        assert (await app.run_job("reconcile_indexes")).success
        app.context.schedule_cron = True
        listed = await app.run_job("list_tags")
        assert listed.success
        keys = [key for key, count in listed.answer["items"]]
        assert keys == [fits.casefold(), ascii_tag, "two_words"]
        for query in ({}, {"query": "blueberry"}):
            for terms, expected in [
                *[([key], 1) for key in keys],
                ([fits, "  TWO   Words  "], 1),
                ([too_long], 0),
                ([ascii_tag, too_long], 0),
                ([ascii_tag, too_long.casefold()], 0),
            ]:
                result = await app.run_job("search", tags=terms, tag_match="all", **query)
                assert result.success, result.answer
                count = len(result.metadata["results"]) if query else result.answer["total_files"]
                assert count == expected, (query, terms)
        invalid = await app.run_job("update_frontmatter", path=path, key="memory_tags", value=[too_long])
        assert not invalid.success and invalid.metadata["file_system"]["error"]["code"] == "invalid_tags"


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"order_by": "TAG"}, {"order": "ASC"}])
async def test_list_tags_order_matches_job_schema(make_app, options):
    async with make_app() as app:
        assert not (await app.run_job("list_tags", **options)).success
        index = app.context.components["tag_index"]["default"]
        with pytest.raises(ValueError, match="order"):
            await index.list_tags(scope=index.source_scope, **options)


@pytest.mark.asyncio
async def test_tag_snapshot_rebuilds_when_normalization_changes(make_app, monkeypatch):
    # The file and its header hash stay identical across the restart.
    header = LocalTagIndex.header.fget
    with monkeypatch.context() as patch:
        patch.setattr(LocalTagIndex, "header", property(lambda self: {**header(self), "tag_normalization": "other"}))
        patch.setattr(LocalTagIndex, "normalize_tags", lambda self, value: ["stale"])
        async with make_app() as app:
            cmd = "echo '---\nmemory_tags: [fresh]\n---\ntext' > remefs://project/note.md"
            assert (await app.run_job("shell", cmd=cmd)).success
            assert (await app.run_job("list_tags")).answer["items"] == [("stale", 1)]
    async with make_app() as app:
        assert (await app.run_job("list_tags")).answer["items"] == [("fresh", 1)]
