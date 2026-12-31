"""Load localized built-in Skills for the workspace."""

from importlib.resources import files

from reme_app.utils import primary_language

BUILTIN_SKILLS = ("reme-cli", "reme-fs-mcp", "reme-record")


def load_skill(name: str, language: str) -> bytes:
    """Read an installed Skill, including its YAML header."""
    if name not in BUILTIN_SKILLS:
        raise ValueError(f"Unknown built-in skill: {name}")
    root = files("reme").joinpath("builtin", "skills")
    code = primary_language(language)
    for directory in (f"{name}_{code}", name) if code else (name,):
        path = root.joinpath(directory, "SKILL.md")
        if path.is_file():
            return path.read_bytes()
    raise FileNotFoundError(f"Missing built-in skill: {name}")
