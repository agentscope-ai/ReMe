"""Tests for DefaultFileChunker."""

import asyncio
import os
import tempfile

import pytest

from reme.components.file_chunker import DefaultFileChunker
from reme.schema import FileChunk, FileFrontMatter


@pytest.mark.parametrize(
    "content",
    [
        "",
        "你好世界\n测试内容",
        "# H\nline 1\nline 2\n",
        "---\nname: t\n---\n# H\n[[target.md]]\nline 2\n",
        "---\nname: t\n---\n\n\n# H\nline 1\nline 2\n",
        "---\nname: t\n---\n",
        "\n\n",
        "---\nname: [invalid\n---\n[[target.md]]\n",
        "---\nname: unclosed\n[[target.md]]",
    ],
)
def test_file_extensions_preserve_identical_plain_text(tmp_path, content):
    """The default chunker keeps the whole file without interpreting Markdown."""
    results = []
    source = content.encode("utf-8")
    for suffix in (".md", ".MD", ".txt"):
        path = tmp_path / f"note{suffix}"
        path.write_bytes(source)
        node, chunks = asyncio.run(DefaultFileChunker().chunk(path))

        assert path.read_bytes() == source
        assert node.path == str(path)
        assert node.front_matter == FileFrontMatter()
        assert node.links == []
        assert node.chunk_ids == [chunk.id for chunk in chunks]
        if content:
            assert len(chunks) == 1
            chunk = chunks[0]
            end_line = content.count("\n") + (not content.endswith("\n"))
            assert (chunk.start_line, chunk.end_line, chunk.text) == (1, end_line, content)
            expected = FileChunk(path=chunk.path, start_line=1, end_line=end_line, text=content).set_hash_id()
            assert chunk.id == expected.id
        else:
            assert chunks == []
        results.append([(chunk.text, chunk.start_line, chunk.end_line) for chunk in chunks])
    assert results[0] == results[1] == results[2]


def test_plain_text_overlaps_preserve_source_ranges_and_ids(tmp_path):
    """Every overlapping chunk includes its unmodified source bytes and range."""
    content = "---\nname: t\n---\n\n\n" + "".join(f"line {i:02d}\n" for i in range(40))
    chunker = DefaultFileChunker(chunk_byte_size=100, overlap_byte_size=8)
    results = []
    for suffix in (".md", ".txt"):
        path = tmp_path / f"note{suffix}"
        path.write_bytes(content.encode("utf-8"))
        node, chunks = asyncio.run(chunker.chunk(path))

        starts = list(range(0, len(content) - chunker.overlap_byte_size, 92))
        assert len(chunks) == len(starts) > 1
        for start, chunk in zip(starts, chunks):
            end = min(start + 100, len(content))
            assert chunk.text == content[start:end]
            assert chunk.start_line == content[:start].count("\n") + 1
            assert chunk.end_line == content[:end].count("\n") + (not content[:end].endswith("\n"))
            expected = FileChunk(
                path=chunk.path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                text=chunk.text,
            ).set_hash_id()
            assert chunk.id == expected.id
        assert node.chunk_ids == [chunk.id for chunk in chunks]
        results.append([(chunk.text, chunk.start_line, chunk.end_line) for chunk in chunks])
    assert results[0] == results[1]


@pytest.mark.parametrize("suffix", [".md", ".txt"])
def test_wikilinks_do_not_change_plain_text_boundaries(tmp_path, suffix):
    """The default path may cut a literal wikilink just like any other text."""
    content = "x" * 90 + "[[a-very-long-target]]" + "y" * 90
    path = tmp_path / f"note{suffix}"
    path.write_bytes(content.encode("utf-8"))
    node, chunks = asyncio.run(DefaultFileChunker(chunk_byte_size=100, overlap_byte_size=10).chunk(path))

    assert [chunk.text for chunk in chunks] == [content[0:100], content[90:190], content[180:]]
    assert node.links == []
    assert node.front_matter == FileFrontMatter()


@pytest.mark.parametrize("overlap", [100, 150])
def test_utf8_survives_nonprogressing_overlap(overlap):
    """A hard cut must not drop a character when the overlap covers the chunk."""
    text = "a" * 99 + "汉" + "b" * 95 + "🌍\nend"
    chunker = DefaultFileChunker(chunk_byte_size=100, overlap_byte_size=overlap)

    chunks = chunker.chunk_content(text, "note.txt", parse_links=False)

    assert "".join(chunk.text for chunk in chunks) == text
    assert all(0 < len(chunk.text.encode("utf-8")) <= 100 for chunk in chunks)
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [(1, 1), (1, 1), (1, 2)]


def test_invalid_encoding_policy_is_validated():
    """Reject misspelled policies instead of silently changing decoding behavior."""
    try:
        DefaultFileChunker(invalid_encoding_policy="ignore")
    except ValueError as exc:
        assert "invalid_encoding_policy" in str(exc)
    else:
        raise AssertionError("invalid encoding policy must be rejected")


def test_constructor_preserves_positional_arguments():
    """New decoding options must not reinterpret the established positional API."""
    chunker = DefaultFileChunker("utf-8", 5000, 100)

    assert chunker.encoding == "utf-8"
    assert chunker.chunk_byte_size == 5000
    assert chunker.overlap_byte_size == 100


@pytest.mark.asyncio
async def test_newlines_are_normalized_before_chunking():
    """Normalize every platform newline without modifying the source bytes."""
    source = b"alpha\r\nbeta\rgamma\n"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(source)
        temp_path = f.name

    try:
        chunker = DefaultFileChunker()
        _, original_chunks = await chunker.chunk(temp_path)
        with open(temp_path, "rb") as f:
            assert f.read() == source
        with open(temp_path, "wb") as f:
            f.write(b"alpha\nbeta\ngamma\n")
        _, normalized_chunks = await chunker.chunk(temp_path)

        assert [chunk.text for chunk in original_chunks] == ["alpha\nbeta\ngamma\n"]
        assert [chunk.id for chunk in original_chunks] == [chunk.id for chunk in normalized_chunks]
    finally:
        os.unlink(temp_path)


@pytest.mark.asyncio
async def test_ascii_replacement_remains_encodable():
    """Replacement mode must survive byte-based chunking with a single-byte codec."""

    source = b"valid\xffinvalid"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(source)
        temp_path = f.name

    try:
        _, chunks = await DefaultFileChunker(encoding="ascii").chunk(temp_path)

        assert [chunk.text for chunk in chunks] == ["valid?invalid"]
        with open(temp_path, "rb") as f:
            assert f.read() == source
    finally:
        os.unlink(temp_path)


@pytest.mark.asyncio
async def test_min_chunk_and_overlap_size():
    """Test that minimum chunk and overlap sizes are enforced."""

    # These values should be clamped to minimums
    chunker = DefaultFileChunker(chunk_byte_size=1, overlap_byte_size=0)
    assert chunker.chunk_byte_size == 100  # minimum
    assert chunker.overlap_byte_size == 4  # minimum

    content = "test"
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
        f.write(content)
        temp_path = f.name

    try:
        _, chunks = await chunker.chunk(temp_path)
        assert len(chunks) == 1
    finally:
        os.unlink(temp_path)
