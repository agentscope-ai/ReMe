"""Recover typed commands from the text envelopes emitted by Hermes skill_commands."""

import re

from .base import blocks, content

_IMAGE_HINTS = re.compile(r"\n(?:\n\[Image attached(?: at)?: [^\n]+\])+\Z")

_SINGLE = re.compile(
    r'\[IMPORTANT: The user has invoked the "([^"\n]+)" skill, indicating they want '
    r"you to follow its instructions\. The full skill content is loaded below\.\]\n\n"
)
_BUNDLE = re.compile(
    r'\[IMPORTANT: The user has invoked the "([^"\n]+)" (?:stacked )?skill bundle, '
    r"loading ([1-9][0-9]*) skills together\. Treat every skill below as active guidance for this turn\.\]\n\n"
)
_AUTO = re.compile(
    r'\[IMPORTANT: The "[^"\n]+" skill is auto-loaded\. Follow its instructions for this session\.\]\n\n'
)
_DIRECTORY = re.compile(
    r"\n\n\[Skill directory: [^\n]+\]\nResolve any relative paths in this skill [^\n]+"
    r"then run them with the terminal tool using the absolute path\."
)
_INSTRUCTION = "The user has provided the following instruction alongside the skill invocation: "
# Optional sections after the directory note, in producer order.
_SECTIONS = (
    ("[Skill config (from ", "\n]"),
    ("[Skill setup note: ", "]"),
    ("[This skill has supporting files (paths relative to the skill directory above):]", "/scripts/foo.js`)."),
)


def _after_payload(text, start):
    """Only a complete directory footer distinguishes a payload from quoted instructions."""
    footer = _DIRECTORY.search(text, start)
    if not footer:
        return None
    end = footer.end()
    for prefix, closing in _SECTIONS:
        if text.startswith("\n\n" + prefix, end):
            offset = text.find(closing, end + len(prefix) + 2)
            if offset < 0:
                return None
            end = offset + len(closing)
    if end == len(text):
        return end
    if text.startswith("\n\n", end):
        return end + 2
    return None


def user_content(raw):
    """Extract requests from Hermes text blocks before redaction and truncation."""
    parts = blocks(raw)
    has_images = any(part.get("type") == "image_url" for part in parts)
    for i, part in enumerate(parts):
        text = part.get("text")
        if not isinstance(text, str) or not text.startswith("[IMPORTANT: The "):
            continue
        # Hermes appends image locations to the caption after the Skill payload.
        caption = _IMAGE_HINTS.sub("", text) if has_images else text
        request = skill_request(caption)
        if request != caption:
            parts[i] = {**part, "text": request}
    return content(parts)


def skill_request(text):
    """Return unrecognized or incomplete envelopes unchanged."""
    # A gateway can prepend several skills to a typed request or slash command.
    start = 0
    while auto := _AUTO.match(text, start):
        start = _after_payload(text, auto.end())
        if start is None:
            return text
    text = text[start:]
    if bundle := _BUNDLE.match(text):
        header, *skills = text[bundle.end() :].split("\n\n[Loaded as part of the ")
        if (
            str(len(skills)) != bundle[2]
            or not re.search(r"(?m)^Skills loaded: .+", header)
            or any(_after_payload(skill, 0) != len(skill) for skill in skills)
        ):
            return text
        command = bundle[1]
        instruction = header.partition("\n\nUser instruction: ")[2]
    elif single := _SINGLE.match(text):
        end = _after_payload(text, single.end())
        if end is None:
            return text
        tail = text[end:]
        if tail.endswith("]"):
            if tail.startswith("[Runtime note:"):
                tail = ""
            elif "\n\n[Runtime note:" in tail:
                tail = tail.rpartition("\n\n[Runtime note:")[0]
        if tail and not tail.startswith(_INSTRUCTION):
            return text
        command = single[1]
        instruction = tail.removeprefix(_INSTRUCTION)
    else:
        return text
    return "/" + command.lstrip("/") + (" " + instruction if instruction else "")
