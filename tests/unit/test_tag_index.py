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
