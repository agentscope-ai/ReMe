"""Exercise the two workspace tools through their installed native bindings."""

import base64
import struct
import zlib

import pytest
from reme_engine import apply_patch, view_image


def patch(*lines):
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


def png(width, height):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + b"\x10\x80\xfe" * width) * height)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def test_ordered_patch_keeps_context_bytes_and_file_mode(tmp_path):
    source = tmp_path / "note"
    source.write_bytes(b"start\r\n  keep  \r\nold\r\n*** marker\nend\n")
    mode = source.stat().st_mode
    result = apply_patch(
        tmp_path,
        patch(
            "*** Add File: extra",
            "+x",
            "*** Update File: note",
            "*** Move to: docs/note",
            "@@ start",
            " keep",
            "-old",
            "+new",
            " *** marker",
            "@@",
            " end",
            "+last",
            "*** End of File",
            "*** Delete File: extra",
        ),
    )
    assert result.replace("\\", "/").splitlines() == ["A extra", "M docs/note", "D extra"]
    moved = tmp_path / "docs" / "note"
    assert moved.read_bytes() == b"start\r\n  keep  \r\nnew\r\n*** marker\nend\nlast\r\n"
    assert moved.stat().st_mode == mode
    assert not source.exists()


def test_mixed_line_endings_including_bare_cr(tmp_path):
    file = tmp_path / "mixed"
    file.write_bytes(b"a\r\nb\rc\nd")
    apply_patch(tmp_path, patch("*** Update File: mixed", " a", " b", "-c", "+C", " d"))
    assert file.read_bytes() == b"a\r\nb\rC\r\nd\r\n"


@pytest.mark.parametrize("marker", ["@@", "@@ separate section", "*** Move to: somewhere"])
def test_marker_in_file_is_literal_context(tmp_path, marker):
    file = tmp_path / "note"
    file.write_text(f"old\n{marker}\nold\n")
    apply_patch(tmp_path, patch("*** Update File: note", f" {marker}", "-old", "+new"))
    assert file.read_text() == f"old\n{marker}\nnew\n"
    assert not (tmp_path / "somewhere").exists()


def test_move_onto_another_hard_link(tmp_path):
    source, target = tmp_path / "old", tmp_path / "new"
    source.write_text("first\n")
    target.hardlink_to(source)
    apply_patch(tmp_path, patch("*** Update File: old", "*** Move to: new", "-first", "+second"))
    assert not source.exists()
    assert target.read_text() == "second\n"


def test_move_through_directory_alias_keeps_the_installed_file(tmp_path):
    folder, alias = tmp_path / "docs", tmp_path / "alias"
    folder.mkdir()
    try:
        alias.symlink_to("docs", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    file = folder / "note"
    file.write_text("first\n")
    apply_patch(tmp_path, patch("*** Update File: docs/note", "*** Move to: alias/note", "-first", "+second"))
    assert file.read_text() == "second\n"


def test_patch_failure_reports_what_committed(tmp_path):
    with pytest.raises(OSError, match="(?s)missing.*A saved"):
        apply_patch(tmp_path, patch("*** Add File: saved", "+good", "*** Update File: missing", "-old", "+new"))
    assert (tmp_path / "saved").read_bytes() == b"good\n"
    with pytest.raises(OSError):
        apply_patch(tmp_path, patch("*** Update File: saved", "@@", "-missing", "+wrong"))
    assert (tmp_path / "saved").read_bytes() == b"good\n"


def test_tools_stay_in_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(png(1, 1))
    with pytest.raises(OSError):
        view_image(root, "../outside")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: ../outside", "+changed"))
    try:
        (root / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(OSError):
        view_image(root, "link/outside")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: link/outside", "+changed"))
    assert outside.read_bytes() == png(1, 1)


@pytest.mark.parametrize(
    "size,detail,expected",
    [((3, 2), "high", (3, 2)), ((2048, 2048), "high", (1600, 1600)), ((6401, 100), "original", (6000, 94))],
)
def test_preview_output_is_decodable_and_obeys_budgets(tmp_path, size, detail, expected):
    path = tmp_path / "picture.bin"
    source = png(*size)
    path.write_bytes(source)
    preview = view_image(tmp_path, path.name, detail=detail)
    prefix, encoded = preview.image_url.split(",", 1)
    data = base64.b64decode(encoded, validate=True)
    assert prefix == "data:image/png;base64"
    assert (preview.width, preview.height) == expected == struct.unpack(">II", data[16:24])
    assert (data == source) == (size == expected)
    assert path.read_bytes() == source


def test_invalid_image_and_detail(tmp_path):
    path = tmp_path / "fake.png"
    path.write_bytes(b"not an image")
    with pytest.raises(OSError):
        view_image(tmp_path, path.name)
    with pytest.raises(ValueError, match="detail"):
        view_image(tmp_path, path.name, detail="tiny")
