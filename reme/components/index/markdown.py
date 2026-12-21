"""Parse the YAML header and the Markdown body independently."""

import logging
import re
from threading import Lock

import yaml
from mistletoe import Document, block_token, span_token
from mistletoe.html_renderer import HTMLRenderer

from ...schema.file_front_matter import FileFrontMatter
from ...schema.file_link import FileLink
from .resolver import document_target

# Fingerprint the parser rules used by each index. A mismatch triggers a source rebuild.
FRONTMATTER_PARSER = 1
LINK_PARSER = 1

# Mistletoe keeps the active document and token extensions in process-wide state.
MARKDOWN_PARSE_LOCK = Lock()
_FRONTMATTER = re.compile(r"\A(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)^---[ \t]*(?=\r?$)", re.MULTILINE | re.DOTALL)
_HEADER_START = re.compile(r"^\s*---[ \t]*(?:\r?\n|$)")
logger = logging.getLogger(__name__)


class _FrontMatterLoader(yaml.SafeLoader):
    """Keep malformed scalar values out of the UTF-8 index without losing sibling fields."""

    def construct_object(self, node, deep=False):
        if not isinstance(node, yaml.ScalarNode):
            return super().construct_object(node, deep)
        try:
            value = super().construct_object(node, deep)
            if isinstance(value, str):
                value.encode("utf-8")
            return value
        except (ValueError, OverflowError, AttributeError, KeyError):
            # Includes invalid calendar dates and unpaired Unicode escapes.
            return None


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split a YAML header after optional blank lines without changing the Markdown body."""
    text = text.removeprefix("\ufeff")
    if match := _FRONTMATTER.match(text):
        return match[1], text[match.end() :]
    return None, text


async def read_frontmatter(chunks, *, path=None):
    """Read UTF-8 chunks only through the closing delimiter, including split CRLF lines."""
    data = bytearray()
    start = 0
    opened = False
    async for chunk in chunks:
        data.extend(chunk)
        while (end := data.find(b"\n", start)) >= 0:
            line = data[start:end].rstrip(b" \t\r")
            start = end + 1
            if not opened:
                if not line:
                    continue
                if line != b"---":
                    return FileFrontMatter()
                opened = True
            elif line == b"---":
                return frontmatter(data[:start].decode(), path=path)[0]
        # A headerless note can start with a single, arbitrarily long line.
        if not opened and not b"---".startswith(data[start:].rstrip(b" \t\r")):
            return FileFrontMatter()
    return frontmatter(data.decode(), path=path)[0]


def frontmatter(text, *, parts=None, path=None):
    header, body = parts if parts is not None else split_frontmatter(text)
    if header is None:
        return FileFrontMatter(), body
    try:
        fields = yaml.load(header, Loader=_FrontMatterLoader)
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        logger.warning("Invalid YAML in %s (%s)", path, type(exc).__name__)
        return FileFrontMatter(), body
    if not isinstance(fields, dict):
        if fields is not None:
            logger.warning("Expected a YAML mapping in %s", path)
        return FileFrontMatter(), body

    # A scalar such as an unquoted date must not invalidate unrelated fields.
    valid = {}
    for key, value in fields.items():
        if not isinstance(key, str) or (key in FileFrontMatter.model_fields and not isinstance(value, str)):
            logger.warning("Ignoring invalid frontmatter field %r in %s", key, path)
            continue
        valid[key] = value
    return FileFrontMatter.model_validate(valid), body


class WikiLink(span_token.SpanToken):
    """Keep aliases, emphasis and delimiters inside a wiki target literal."""

    pattern = re.compile(r"\[\[([^\[\]#|\n]+)(?:#([^\[\]|\n]+))?(?:\|[^\[\]\n]+)?\]\]")
    parse_inner = False
    precedence = 2

    def __init__(self, match):
        self.target = match[1].strip()
        self.anchor = (match[2] or "").strip() or None


def _targets(body):
    # HTMLRenderer installs the block and inline HTML tokens. We never render HTML.
    with MARKDOWN_PARSE_LOCK, HTMLRenderer():
        span_token.add_token(WikiLink)
        root = Document(body.replace("\r\n", "\n").replace("\r", "\n"))
    stack = [root]
    while stack:
        token = stack.pop()
        if isinstance(token, WikiLink):
            yield token.target, token.anchor, True
        elif isinstance(token, span_token.Link):
            yield token.target, None, False
        elif not isinstance(token, (span_token.Image, span_token.InlineCode, block_token.BlockCode)):
            stack.extend(reversed(token.children or ()))
            if isinstance(token, block_token.Table) and token.header:
                stack.append(token.header)


def file_links(body: str, path: str, *, short_links: list[FileLink] | None = None) -> list[FileLink]:
    """Extract document links. A graph can defer bare wiki names until it knows the reader's scope."""
    if "[" not in body:
        return []
    links, names = {}, {}
    for raw, anchor, wiki in _targets(body):
        result = document_target(raw, path, wiki=wiki)
        if result is None:
            continue
        target, fragment, short = result
        anchor = anchor if wiki else fragment
        group = names if short and short_links is not None else links
        group[target, anchor] = FileLink(source_path=path, target_path=target, target_anchor=anchor)
    if short_links is not None:
        short_links.extend(names.values())
    return list(links.values())


class _UniqueLoader(yaml.SafeLoader):
    """Edits must never silently discard duplicate or ambiguous fields."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value) or any(not isinstance(key, str) for key in result):
            raise ValueError("Expected unique string keys in Markdown frontmatter")
        return result


def editable_frontmatter(text):
    raw, body = split_frontmatter(text)
    if raw is None:
        if _HEADER_START.match(body):
            raise ValueError("Unterminated frontmatter")
        return {}, "\n" + body
    fields = yaml.load(raw, Loader=_UniqueLoader) if raw.strip() else {}
    if not isinstance(fields, dict):
        raise ValueError("Expected a YAML mapping")
    return fields, body


def render_markdown(fields, body):
    header = yaml.safe_dump(fields, sort_keys=False, allow_unicode=True)
    return f"---\n{header}---{body}".encode()


def split_patch_body(text: str) -> tuple[str, str]:
    """Keep the header, BOM and delimiter line ending outside Markdown patch matching."""
    raw, body = split_frontmatter(text)
    prefix = text[: len(text) - len(body)]
    if raw is not None:
        newline = "\r\n" if body.startswith("\r\n") else "\n"
        return prefix + newline, body.removeprefix(newline)
    return prefix, body


def starts_frontmatter(text: str) -> bool:
    return bool(_HEADER_START.match(text.removeprefix("\ufeff")))
