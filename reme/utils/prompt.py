"""Prompt template loader and formatter with conditional-line and i18n support."""

import inspect
import json
import re
from importlib.resources import files
from pathlib import Path

import yaml

# Matches a leading flag tag at line start: "[flag] rest of line".
_FLAG_PATTERN = re.compile(r"^\[(\w+)]")


def primary_language(language: str) -> str:
    """Use only a primary language subtag, including for packaged resource names."""
    code = language.strip().lower().replace("_", "-").partition("-")[0]
    return code if re.fullmatch("[a-z]{2,8}", code) else ""


def _candidate_keys(name: str, language: str) -> tuple[str, ...]:
    return (f"{name}_{language}", name) if language else (name,)


def _localized_text(data: dict, name: str, language: str) -> str | None:
    for key in _candidate_keys(name, language):
        value = data.get(key)
        if isinstance(value, str) and (value.strip() or key == name):
            return value.strip()
    return None


def pop_description_translation(options: dict, language: str) -> str | None:
    """Consume translation metadata so it cannot become a Job argument or a public schema keyword."""
    variants = {key: options.pop(key) for key in tuple(options) if key.startswith("description_")}
    return _localized_text(variants, "description", language)


def localized_schema(schema: dict | bool, language: str) -> dict | bool:
    """Resolve schema annotations without translating property names, examples or literal values."""
    return _localized_schema(schema, primary_language(language))


def _localized_schema(schema: dict | bool, language: str) -> dict | bool:
    if isinstance(schema, bool):
        return schema
    result = dict(schema)
    if translation := pop_description_translation(result, language):
        result["description"] = translation
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if key in schema:
            result[key] = {k: _localized_schema(v, language) for k, v in schema[key].items()}
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in schema:
            result[key] = [_localized_schema(v, language) for v in schema[key]]
    for key in (
        "items",
        "contains",
        "additionalProperties",
        "if",
        "then",
        "else",
        "not",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
        "contentSchema",
    ):
        if isinstance(schema.get(key), dict):
            result[key] = _localized_schema(schema[key], language)
    return result


class PromptHandler:
    """Loads prompts from YAML/JSON files and renders them with optional flags.

    Template keys may carry a language suffix (``key_en``, ``key_zh``); lookups
    fall back to the bare key when no localized variant exists. Lines tagged
    with ``[flag]`` are kept only when the matching boolean kwarg is truthy.
    """

    _SUPPORTED_EXTENSIONS = {".yaml", ".yml", ".json"}

    def __init__(self, language: str = "", **kwargs):
        # Non-string kwargs are silently dropped — prompts must be strings.
        self.data: dict[str, str] = {k: v for k, v in kwargs.items() if isinstance(v, str)}
        self.language = primary_language(language)

    # ----- Loading -------------------------------------------------------

    @classmethod
    def for_class(cls, owner: type, language: str) -> "PromptHandler":
        """Load inherited templates using the application's primary language."""
        handler = cls(language=language)
        for base in reversed(owner.__mro__):
            handler.load_prompt_by_class(base)
        return handler

    def load_skill(self, name: str) -> str:
        """Read the localized Markdown body of a built-in skill."""
        if name not in ("reme", "record-skill", "index-skill"):
            raise ValueError(f"Unknown built-in skill: {name}")
        root = files("reme").joinpath("builtin", "skills")
        for directory in _candidate_keys(name, self.language):
            path = root.joinpath(directory, "SKILL.md")
            if path.is_file():
                return path.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
        raise FileNotFoundError(f"Missing built-in skill: {name}")

    def load_prompt_by_file(
        self,
        prompt_file_path: str | Path | None = None,
        overwrite: bool = True,
    ) -> "PromptHandler":
        """Load prompts from a YAML or JSON file; silently skip on any error."""
        if prompt_file_path is None:
            return self

        path = Path(prompt_file_path)
        if not path.exists() or path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
            return self

        return self.load_prompt_dict(self._parse_prompt_file(path), overwrite)

    @staticmethod
    def _parse_prompt_file(path: Path) -> dict | None:
        """Parse a YAML or JSON prompt file; return None on any parse error."""
        try:
            with path.open(encoding="utf-8") as f:
                if path.suffix.lower() in (".yaml", ".yml"):
                    return yaml.safe_load(f)
                return json.load(f)
        except (json.JSONDecodeError, yaml.YAMLError, OSError):
            return None

    def load_prompt_by_class(self, cls: type, overwrite: bool = True) -> "PromptHandler":
        """Load prompts from ``<class_module>.yaml`` (or ``.yml``) next to `cls`."""
        try:
            base_path = Path(inspect.getfile(cls)).with_suffix("")
        except (TypeError, OSError):
            return self

        for ext in (".yaml", ".yml"):
            candidate = base_path.with_suffix(ext)
            if candidate.exists():
                return self.load_prompt_by_file(candidate, overwrite)
        return self

    def load_prompt_dict(self, prompt_dict: dict | None = None, overwrite: bool = True) -> "PromptHandler":
        """Merge string entries from `prompt_dict` into the in-memory store."""
        if not isinstance(prompt_dict, dict):
            return self

        for key, value in prompt_dict.items():
            if isinstance(value, str) and (overwrite or key not in self.data):
                # A subclass may ship only its default template. A translation of
                # the parent's task would silently run the wrong instructions.
                if overwrite and self.language and (localized := f"{key}_{self.language}") not in prompt_dict:
                    self.data.pop(localized, None)
                self.data[key] = value
        return self

    # ----- Lookup --------------------------------------------------------

    def get_prompt(self, prompt_name: str) -> str:
        """Return the template, preferring the language-suffixed variant when set."""
        text = _localized_text(self.data, prompt_name, self.language)
        if text is not None:
            return text
        raise KeyError(
            f"Prompt '{prompt_name}' not found. Available: {list(self.data.keys())[:10]}",
        )

    # ----- Formatting ----------------------------------------------------

    @staticmethod
    def render_template(template: str, **values: str) -> str:
        """Substitute named values once. Preserve JSON, Markdown and unknown placeholders literally."""
        return re.sub(r"\{(\w+)\}", lambda match: values.get(match[1], match[0]), template)

    def prompt_format(self, prompt_name: str, **kwargs) -> str:
        """Render a prompt: strip inactive ``[flag]`` lines, then ``str.format`` it.

        Boolean kwargs are treated as flag toggles; the rest are format variables.
        """
        prompt = self.get_prompt(prompt_name)
        flags = {k: v for k, v in kwargs.items() if isinstance(v, bool)}
        formats = {k: v for k, v in kwargs.items() if not isinstance(v, bool)}

        prompt = self._apply_flag_filter(prompt, flags)

        return prompt.format(**formats).strip() if formats else prompt

    @staticmethod
    def _apply_flag_filter(prompt: str, flags: dict[str, bool]) -> str:
        """Preserve unflagged lines and render lines whose flag is set."""
        lines = []
        for line in prompt.split("\n"):
            flag = _FLAG_PATTERN.match(line)
            if flag is None:
                lines.append(line)
            elif flags.get(flag[1], False):
                lines.append(line[flag.end() :].lstrip())
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"PromptHandler(language='{self.language}', num_prompts={len(self.data)})"
