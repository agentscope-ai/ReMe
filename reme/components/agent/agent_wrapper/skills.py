"""Built-in ReMe skills distributed with the Python package."""

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=2)
def reme_skill(chinese: bool) -> str:
    """Read the selected skill body from the installed package."""
    directory = "reme_zh" if chinese else "reme"
    markdown = files("reme").joinpath("builtin", "skills", directory, "SKILL.md").read_text(encoding="utf-8")
    return markdown.split("\n---\n", 1)[1].strip()
