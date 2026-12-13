"""Exercise workspace patches and image previews through installed native bindings."""

import base64

import pytest
from reme_engine import apply_patch, view_image_bytes

# This narrow PNG exceeds the high-detail edge limit but fits at original detail.
PNG_4096X2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAEAAAAAACCAIAAABX146FAAAAOUlEQVR4nO3OMQ0AAAgAICMY2eTOCJ56"
    "sBGAyGoAAAAAAAAAAAAAAOC5OB8AAAAAAAAAAAAAAACrAVViwuD93U5gAAAAAElFTkSuQmCC"
)


def patch(*lines):
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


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


def test_patch_stays_in_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"unchanged")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: ../outside", "+changed"))
    try:
        (root / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: link/outside", "+changed"))
    assert outside.read_bytes() == b"unchanged"


def test_preview_binding_forwards_detail():
    high = view_image_bytes(PNG_4096X2, detail="high")
    original = view_image_bytes(PNG_4096X2, detail="original")
    assert (high.width, high.height) == (2048, 1)
    assert (original.width, original.height) == (4096, 2)
    assert original.image_url == "data:image/png;base64," + base64.b64encode(PNG_4096X2).decode()


def test_invalid_image_and_detail():
    with pytest.raises(OSError):
        view_image_bytes(b"not an image")
    with pytest.raises(ValueError, match="detail"):
        view_image_bytes(PNG_4096X2, detail="tiny")
