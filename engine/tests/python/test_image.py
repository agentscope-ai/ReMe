"""Check the image preview interface and detail limits."""

import base64

import pytest
from reme_engine import view_image_bytes

# This narrow PNG exceeds the high-detail edge limit but fits at original detail.
PNG_4096X2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAEAAAAAACCAIAAABX146FAAAAOUlEQVR4nO3OMQ0AAAgAICMY2eTOCJ56"
    "sBGAyGoAAAAAAAAAAAAAAOC5OB8AAAAAAAAAAAAAAACrAVViwuD93U5gAAAAAElFTkSuQmCC"
)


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
