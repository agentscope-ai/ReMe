"""Extract the visible request from complete Hermes skill messages."""

import re

from .base import blocks, content

_IMAGE_HINTS = re.compile(r"\n(?:\n\[Image attached(?: at)?: [^\n]+\])+\Z")
_AUTO = re.compile(r'\[IMPORTANT: The "[^"\n]+" skill is auto-loaded\.[^\]\n]*\]\n\n')
_INVOCATION = re.compile(
    r'\[IMPORTANT: The user has invoked the "([^"\n]+)" '
    r"(?:skill, |(?:stacked )?skill bundle, loading ([1-9][0-9]*) skills together\. )"
    r"[^\]\n]+\]\n\n"
)
_DIRECTORY = re.compile(r"\n\n\[Skill directory: [^\n]+\]\nResolve any relative paths [^\n]+absolute path\.")
_INSTRUCTION = "The user has provided the following instruction alongside the skill invocation: "
# Optional sections after the directory note, in producer order.
_SECTIONS = (
    ("\n\n[Skill config (", re.compile(r"\n\]")),
    ("\n\n[Skill setup note: ", re.compile(r"\]")),
    ("\n\n[This skill has supporting files", re.compile(r"\n\nLoad any of these with skill_view\([^\n]+\)\.")),
)


def _after_payload(text, start):
    """Require a complete footer before treating any following text as user input."""
    footer = _DIRECTORY.search(text, start)
    if not footer:
        return None
    end = footer.end()
    for prefix, closing in _SECTIONS:
        if text.startswith(prefix, end):
            section = closing.search(text, end + len(prefix))
            if not section:
                return None
            end = section.end()
    if end == len(text):
        return end
    return end + 2 if text.startswith("\n\n", end) else None


def skill_request(text):
    """Strip complete auto-loads, then recover a single command or a bundle."""
    start = 0
    while auto := _AUTO.match(text, start):
        start = _after_payload(text, auto.end())
        if start is None:
            return text
    text = text[start:]
    invocation = _INVOCATION.match(text)
    if not invocation:
        return text

    name, count = invocation.groups()
    command = "/" + name.lstrip("/")
    if count:
        header, *skills = text[invocation.end() :].split("\n\n[Loaded as part of the ")
        if (
            str(len(skills)) != count
            or not re.search(r"(?m)^Skills loaded: .+", header)
            or any(_after_payload(skill, 0) != len(skill) for skill in skills)
        ):
            return text
        instruction = header.partition("\n\nUser instruction: ")[2]
    else:
        end = _after_payload(text, invocation.end())
        if end is None:
            return text
        tail = text[end:]
        if not tail or re.fullmatch(r"\[Runtime note: [^\]\n]+\]", tail):
            return command
        if not tail.startswith(_INSTRUCTION):
            return text
        # After this marker a quoted runtime note is indistinguishable from an injected one.
        instruction = tail.removeprefix(_INSTRUCTION)
    return f"{command} {instruction}" if instruction else command


def user_content(raw):
    """Extract requests from Hermes text blocks before redaction and truncation."""
    parts = blocks(raw)
    has_images = any(part.get("type") == "image_url" for part in parts)
    for i, part in enumerate(parts):
        text = part.get("text")
        if not isinstance(text, str):
            continue
        # Hermes appends image locations only to the first text block.
        caption = _IMAGE_HINTS.sub("", text) if has_images else text
        has_images = False
        request = skill_request(caption)
        if request != caption:
            parts[i] = {**part, "text": request}
    return content(parts)
