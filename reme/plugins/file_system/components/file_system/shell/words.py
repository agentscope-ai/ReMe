"""Quoted shell words and lexical scanning for the restricted command language."""

import re
from dataclasses import dataclass, replace
from itertools import product

from reme.core.schema.file_system_error import FileSystemError

from ..patterns import alternatives

# NUL cannot occur in an argv string. Reserve it for unknown values during preflight.
DYNAMIC = "\0"
VARIABLE = re.compile(r"\$(?:\{([A-Za-z_]\w*|\?)(?::-([^{}$\n]*))?\}|([A-Za-z_]\w*|\?))", re.ASCII)


def syntax(message):
    return FileSystemError("shell_syntax", message)


def check_dynamic_option(template, value):
    """Before --, only a static long option may carry a dynamic value."""
    if not value.startswith("-"):
        return
    key, separator, _ = template.partition("=")
    if not (separator and key.startswith("--") and not VARIABLE.search(key) and DYNAMIC not in key):
        raise syntax("dynamic values beginning with '-' require --")


def assign(variables, name, value, limit):
    variables[name] = value
    if sum(len(item.encode()) for item in variables.values()) > limit:
        raise FileSystemError("limit_exceeded", "shell variables exceed max_cmd_bytes")


def literal_glob(text):
    return "".join({"*": "[*]", "?": "[?]", "[": "[[]"}.get(char, char) for char in text)


@dataclass(frozen=True)
class Part:
    text: str
    variables: bool = False
    glob: bool = False
    program: tuple | None = None


@dataclass(frozen=True)
class Word:
    parts: tuple[Part, ...]

    @property
    def text(self):
        return "".join(part.text for part in self.parts)

    @property
    def dynamic(self):
        return any(part.program is not None or part.variables and "$" in part.text for part in self.parts)

    def check_option(self, value, after_options):
        if self.dynamic and not after_options:
            template = "".join(DYNAMIC if part.program is not None else part.text for part in self.parts)
            check_dynamic_option(template, value)

    def variants(self, limits):
        """Expand only static, unquoted parts of a path, before variable substitution."""
        if not any(part.glob and "{" in part.text and "," in part.text for part in self.parts):
            yield self
            return
        choices = []
        count = 1
        for part in self.parts:
            values = tuple(alternatives(part.text, max_bytes=limits.max_cmd_bytes)) if part.glob else (part.text,)
            count *= len(values)
            if count > min(limits.max_entries, 1024):
                raise FileSystemError("limit_exceeded", "too many path alternatives")
            choices.append(tuple(replace(part, text=value) for value in values))
        budget = limits.max_cmd_bytes
        for parts in product(*choices):
            word = Word(parts)
            budget -= len(word.text.encode())
            if budget < 0:
                raise FileSystemError("limit_exceeded", "expanded path budget exceeded")
            yield word

    def expand(self, variables, limit):
        value, pattern, has_glob = [], [], False
        for part in self.parts:
            cursor = 0
            matches = VARIABLE.finditer(part.text) if part.variables else ()
            for match in matches:
                prefix = part.text[cursor : match.start()]
                name = match[1] or match[3]
                replacement = variables.get(name)
                if not replacement and match[2] is not None:
                    replacement = match[2]
                if replacement is None:
                    raise syntax(f"undefined variable: {name}")
                limit -= len(replacement.encode()) - len(match[0].encode())
                if limit < 0:
                    raise FileSystemError("limit_exceeded", "expanded word exceeds max_cmd_bytes")
                value.extend((prefix, replacement))
                pattern.extend((prefix if part.glob else literal_glob(prefix), literal_glob(replacement)))
                has_glob |= part.glob and any(c in prefix for c in "*?[")
                cursor = match.end()
            tail = part.text[cursor:]
            if part.variables and "$" in VARIABLE.sub("", part.text):
                raise syntax("unsupported variable syntax")
            limit -= len(part.text.encode())
            if limit < 0:
                raise FileSystemError("limit_exceeded", "expanded word exceeds max_cmd_bytes")
            value.append(tail)
            pattern.append(tail if part.glob else literal_glob(tail))
            has_glob |= part.glob and any(c in tail for c in "*?[")
        return "".join(value), "".join(pattern), has_glob


@dataclass(frozen=True)
class HereDocument:
    body: Word


DELIMITER = re.compile(r"""[ \t]*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1(?=[ \t\r\n;|&<>])""")


class Lexer:
    """Parse substitutions recursively and keep literal document bodies out of the token stream."""

    def __init__(self, source, parse_tokens, max_depth):
        self.source = source
        self.parse_tokens = parse_tokens
        self.max_depth = max_depth
        self.index = 0

    def program(self, depth=0):
        if depth > self.max_depth:
            raise syntax("command substitution nesting limit exceeded")
        tokens, pending = [], []
        while self.index < len(self.source):
            char = self.source[self.index]
            pair = self.source[self.index : self.index + 2]
            if char == ")" and depth:
                break
            if char in " \t\r":
                self.index += 1
            elif char == "\n":
                self.index += 1
                for position, delimiter, quoted in pending:
                    tokens[position] = HereDocument(self.heredoc(delimiter, quoted, depth))
                pending.clear()
                if not tokens or tokens[-1] not in ("|", "&&", "||"):
                    tokens.append(";")
            elif pair == "<<":
                self.index += 2
                match = DELIMITER.match(self.source, self.index)
                if not match:
                    raise syntax("here-document requires a delimiter and newline")
                self.index = match.end()
                pending.append((len(tokens), match[2], bool(match[1])))
                tokens.append(None)
            elif pair == "2>" and self.source.startswith("2>&1", self.index):
                self.index += 4
                if self.index < len(self.source) and self.source[self.index] not in " \t\r\n;|&<>)":
                    raise syntax("unsupported descriptor redirection")
                tokens.append("2>&1")
            elif pair in ("&&", "||", ">>", ">|", "2>"):
                tokens.append(pair)
                self.index += 2
            elif char in ";|<>":
                tokens.append(char)
                self.index += 1
            elif char in "&()`#":
                raise syntax("unsupported shell syntax")
            elif self.source.startswith("\\\n", self.index):
                self.index += 2
            else:
                word = self.word(depth)
                if (
                    self.source[self.index : self.index + 1] in ("<", ">")
                    and word.text.isdigit()
                    and all(part.glob for part in word.parts)
                ):
                    raise syntax("unsupported descriptor redirection")
                tokens.append(word)
        if pending:
            raise syntax("missing here-document body")
        if depth:
            if self.index == len(self.source):
                raise syntax("unterminated command substitution")
            self.index += 1
        return self.parse_tokens(tokens)

    def heredoc(self, delimiter, quoted, depth):
        start = self.index
        while self.index < len(self.source):
            end = self.source.find("\n", self.index)
            end = len(self.source) if end < 0 else end
            line = self.source[self.index : end]
            body_end = self.index
            self.index = min(end + 1, len(self.source))
            if line.removesuffix("\r") == delimiter:
                body = self.source[start:body_end]
                if quoted:
                    return Word((Part(body),))
                scanner = Lexer(body, self.parse_tokens, self.max_depth)
                return scanner.word(depth, document=True)
        raise syntax(f"missing here-document terminator: {delimiter}")

    def word(self, depth, *, document=False):
        parts, buffer = [], []
        quote = None

        def flush():
            if buffer:
                parts.append(Part("".join(buffer), quote != "'", not document and quote is None))
                buffer.clear()

        while self.index < len(self.source):
            char = self.source[self.index]
            if not document and quote is None and char in " \t\r\n;|&<>()#":
                break
            self.index += 1
            if not document and char in "'\"" and quote in (None, char):
                flush()
                if quote is None:
                    quote = char
                    if self.source.startswith(char, self.index):
                        parts.append(Part(""))
                else:
                    quote = None
            elif quote != "'" and char == "\\":
                if self.index == len(self.source):
                    raise syntax("trailing escape")
                following = self.source[self.index]
                escapes = "\\$`\n" if document else '\\"$`\n'
                if (quote or document) and following not in escapes:
                    buffer.append(char)
                    continue
                self.index += 1
                if following != "\n":
                    flush()
                    parts.append(Part(following))
            elif quote != "'" and char == "$" and self.source.startswith("(", self.index):
                flush()
                self.index += 1
                parts.append(Part(DYNAMIC, program=self.program(depth + 1)))
            elif quote != "'" and char == "`":
                raise syntax("backtick substitution is not supported")
            else:
                buffer.append(char)
        if quote:
            raise syntax("unterminated quote")
        flush()
        return Word(tuple(parts) or (Part(""),))
