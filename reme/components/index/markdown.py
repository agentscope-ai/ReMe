"""Shared Markdown parsing for callers that use mistletoe."""

from threading import Lock
import re
from posixpath import dirname, join, normpath
from urllib.parse import unquote, urlsplit

import yaml

from ...schema.file_front_matter import FileFrontMatter
from ...schema.file_link import FileLink
from ...schema.file_system_error import FileSystemError
from ...schema.file_path import RemePath

# Both Document and MarkdownRenderer use process-wide parser state.
MARKDOWN_PARSE_LOCK = Lock()
_FRONTMATTER = re.compile(r"\A(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)^---[ \t]*(?=\r?$)", re.MULTILINE | re.DOTALL)


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split a YAML header after optional blank lines without changing the Markdown body."""
    text = text.removeprefix("\ufeff")
    if match := _FRONTMATTER.match(text):
        return match[1], text[match.end() :]
    return None, text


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


def frontmatter(text, *, parts=None):
    header, body = parts if parts is not None else split_frontmatter(text)
    if header is None:
        return FileFrontMatter(), body
    try:
        fields = yaml.safe_load(header)
        return FileFrontMatter.model_validate(fields or {}), body
    except (ValueError, yaml.YAMLError):
        return FileFrontMatter(), body


def file_links(body, path):
    links = {(link.target_path, link.target_anchor): link for link in markdown_file_links(body, path)}
    for match in re.finditer(r"\[\[([^\[\]#|\n]+)(?:#([^\[\]|\n]+))?(?:\|[^\[\]\n]+)?\]\]", body):
        target = match[1].strip()
        try:
            if not target or RemePath.from_relative(target).is_root:
                continue
        except FileSystemError:
            continue
        anchor = (match[2] or "").strip() or None
        links[target, anchor] = FileLink(source_path=path, target_path=target, target_anchor=anchor)
    return list(links.values())
