"""Bounded comma alternatives shared by URI expansion and search globs."""

from fnmatch import fnmatchcase

from reme.core.schema.file_system_error import FileSystemError


def _alternatives(text):
    stack = []
    for index, char in enumerate(text):
        if char == "{":
            if len(stack) == 16:
                raise FileSystemError("limit_exceeded", "brace nesting exceeds 16")
            stack.append([index])
        elif char == "," and stack:
            stack[-1].append(index)
        elif char == "}" and stack:
            edges = stack.pop()
            if len(edges) > 1:
                edges.append(index)
                if not stack:
                    return edges
                # Find the outer list first, so a{b,c{d,e}} yields ab only once.
    return None


def alternatives(text, *, limit=1024, max_bytes=32768):
    """Expand static comma lists in order, without interpreting ranges or expressions."""
    pending = [text]
    remaining = max_bytes
    while pending:
        value = pending.pop()
        edges = _alternatives(value) if "{" in value and "," in value else None
        if edges is None:
            remaining -= len(value.encode())
            limit -= 1
            if remaining < 0 or limit < 0:
                raise FileSystemError("limit_exceeded", "brace expansion too large")
            yield value
            continue
        prefix, suffix = value[: edges[0]], value[edges[-1] + 1 :]
        if len(pending) + len(edges) - 1 > limit or (len(prefix) + len(suffix)) * (len(edges) - 1) > remaining:
            raise FileSystemError("limit_exceeded", "brace expansion too large")
        for start, end in reversed(list(zip(edges, edges[1:]))):
            pending.append(prefix + value[start + 1 : end] + suffix)


def _match_path(parts, pattern):
    """Only a complete ** component may consume multiple directories."""
    index = cursor = 0
    recursive = None
    while index < len(parts):
        if cursor < len(pattern) and pattern[cursor] == "**":
            recursive = cursor, index
            cursor += 1
        elif cursor < len(pattern) and fnmatchcase(parts[index], pattern[cursor]):
            cursor += 1
            index += 1
        elif recursive is not None:
            star, start = recursive
            index = start + 1
            recursive = star, index
            cursor = star + 1
        else:
            return False
    return all(part == "**" for part in pattern[cursor:])


class FileGlobs:
    """Last matching rule wins. A list of exclusions starts from all files."""

    def __init__(self, globs):
        self.rules = []
        for glob in globs:
            positive = not glob.startswith("!")
            for pattern in alternatives(glob.removeprefix("!"), limit=1024 - len(self.rules)):
                components = tuple(pattern.removeprefix("/").split("/")) if "/" in pattern else None
                self.rules.append((positive, pattern, components))
        self.has_includes = any(positive for positive, _, _ in self.rules)

    def matches(self, path):
        for positive, pattern, components in reversed(self.rules):
            matches = _match_path(path.parts, components) if components else fnmatchcase(path.name, pattern)
            if matches:
                return positive
        return not self.has_includes
