"""Shared Markdown parsing for callers that use mistletoe."""

from threading import Lock
from html.parser import HTMLParser
import re
from posixpath import dirname, join, normpath
from urllib.parse import unquote, urlsplit

from ...schema.file_link import FileLink

# Document and renderers use process-wide parser state.
MARKDOWN_PARSE_LOCK = Lock()
_FRONTMATTER = re.compile(r"\A(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)^---[ \t]*(?=\r?$)", re.MULTILINE | re.DOTALL)


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split a YAML header after optional blank lines without changing the Markdown body."""
    text = text.removeprefix("\ufeff")
    if match := _FRONTMATTER.match(text):
        return match[1], text[match.end() :]
    return None, text


class _HtmlLinkTargets(HTMLParser):
    """Include raw HTML references supported by Markdown, outside code examples."""

    def __init__(self):
        super().__init__()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        self.targets.update(value for key, value in attrs if key in {"href", "src"} and value)


def markdown_link_targets(content: str) -> set[str]:
    """Collect Markdown links and image targets outside code spans and blocks."""
    if not content:
        return set()
    from mistletoe.block_token import Document, BlockCode, CodeFence, HtmlBlock
    from mistletoe.span_token import Image, Link, InlineCode, HtmlSpan
    from mistletoe.html_renderer import HTMLRenderer

    with MARKDOWN_PARSE_LOCK, HTMLRenderer():
        document = Document(content.replace("\r\n", "\n"))

    targets = set()
    nodes = [document]
    while nodes:
        node = nodes.pop()
        if isinstance(node, (BlockCode, CodeFence, InlineCode)):
            continue
        if isinstance(node, Link):
            targets.add(node.target)
        elif isinstance(node, Image):
            targets.add(node.src)
        elif isinstance(node, (HtmlBlock, HtmlSpan)):
            parser = _HtmlLinkTargets()
            parser.feed(node.content)
            targets.update(parser.targets)
        nodes.extend(node.children or ())
    return targets


def markdown_file_links(content: str, source_path: str) -> list[FileLink]:
    """Resolve ordinary relative Markdown document links into workspace graph edges."""
    if "](" not in content:
        return []
    from mistletoe.span_token import Link, tokenize_inner

    # Span parsing preserves the chunker's large-document fallback: no block AST is constructed.
    lines, fence, fence_context = [], "", (0, 0)
    for line in content.splitlines():
        logical = line
        quotes, list_indent = 0, 0
        while container := re.match(r"^ {0,3}(?:>[ \t]?|(?:[-+*]|\d{1,9}[.)])[ \t]+)", logical):
            if ">" in container[0]:
                quotes += 1
                list_indent = 0
            else:
                list_indent += container.end()
            logical = logical[container.end() :]
        indent = list_indent + len(logical) - len(logical.lstrip(" "))
        if fence and line.strip() and (quotes < fence_context[0] or indent < fence_context[1]):
            fence = ""
        if fence and quotes == fence_context[0] and not list_indent:
            logical = logical[fence_context[1] :]
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", logical)
        if marker:
            value = marker[1]
            if not fence:
                fence = value
                fence_context = quotes, list_indent
            elif (
                quotes == fence_context[0]
                and not list_indent
                and value[0] == fence[0]
                and len(value) >= len(fence)
                and not logical[marker.end() :].strip()
            ):
                fence = ""
        elif not fence and not logical.startswith(("    ", "\t")):
            lines.append(line)
    with MARKDOWN_PARSE_LOCK:
        nodes = list(tokenize_inner("\n".join(lines)))
    targets = set()
    while nodes:
        node = nodes.pop()
        if isinstance(node, Link):
            targets.add(node.target)
        nodes.extend(node.children or ())
    links = []
    for target in sorted(targets):
        try:
            url = urlsplit(target)
        except ValueError:
            continue
        path = unquote(url.path)
        if url.scheme or url.netloc or not path or path.startswith("/") or "\\" in path:
            continue
        resolved = normpath(join(dirname(source_path), path))
        if resolved == ".." or resolved.startswith(("../", "/")) or not resolved.lower().endswith(".md"):
            continue
        links.append(
            FileLink(source_path=source_path, target_path=resolved, target_anchor=unquote(url.fragment) or None),
        )
    return links
