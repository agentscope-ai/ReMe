"""Restricted shell words, syntax trees, and URI patterns."""

import fnmatch
import re
from dataclasses import dataclass
from urllib.parse import unquote

from ....schema.file_path import RemePath, decode_part
from ....schema.file_system import FileSystemError

VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z_0-9]*)\}|([A-Za-z_][A-Za-z_0-9]*))")


def syntax(message):
    return FileSystemError("shell_syntax", message)


def argument_error(message):
    return FileSystemError("invalid_arguments", message)


def integer(value, *, minimum=0):
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise argument_error(f"expected an integer: {value}") from exc
    if minimum is not None and result < minimum:
        raise argument_error(f"integer must be >= {minimum}")
    return result


def literal_glob(text):
    return "".join({"*": "[*]", "?": "[?]", "[": "[[]"}.get(char, char) for char in text)


@dataclass(frozen=True)
class Part:
    text: str
    variables: bool = False
    glob: bool = False


@dataclass(frozen=True)
class Word:
    parts: tuple[Part, ...]

    @property
    def text(self):
        return "".join(part.text for part in self.parts)

    @property
    def dynamic(self):
        return any(part.variables and "$" in part.text for part in self.parts)

    @property
    def static_option(self):
        key, separator, _ = self.text.partition("=")
        return bool(separator and key.startswith("--") and not VARIABLE.search(key))

    def expand(self, variables):
        value, pattern, has_glob = [], [], False
        for part in self.parts:
            cursor = 0
            matches = VARIABLE.finditer(part.text) if part.variables else ()
            for match in matches:
                prefix = part.text[cursor : match.start()]
                name = match.group(1) or match.group(2)
                if name not in variables:
                    raise syntax(f"undefined loop variable: {name}")
                value.extend((prefix, variables[name]))
                pattern.extend((prefix if part.glob else literal_glob(prefix), literal_glob(variables[name])))
                has_glob |= part.glob and any(c in prefix for c in "*?[")
                cursor = match.end()
            tail = part.text[cursor:]
            if part.variables and "$" in VARIABLE.sub("", part.text):
                raise syntax("unsupported variable syntax")
            value.append(tail)
            pattern.append(tail if part.glob else literal_glob(tail))
            has_glob |= part.glob and any(c in tail for c in "*?[")
        return "".join(value), "".join(pattern), has_glob


def lex(source):
    tokens, parts, buffer = [], [], []
    index = 0

    def flush_part():
        if buffer:
            parts.append(Part("".join(buffer), True, True))
            buffer.clear()

    def flush_word():
        flush_part()
        if parts:
            tokens.append(Word(tuple(parts)))
            parts.clear()

    while index < len(source):
        char = source[index]
        if char in " \t\r":
            flush_word()
        elif char in ";\n|&<>":
            if char in "<>" and buffer and "".join(buffer).isdigit() and not parts:
                raise syntax("descriptor redirection is not supported")
            flush_word()
            pair = source[index : index + 2]
            if pair in ("&&", "||", ">>"):
                tokens.append(pair)
                index += 1
            elif char == "&" or pair == "<<":
                raise syntax("background jobs and heredocs are not supported")
            else:
                tokens.append(";" if char == "\n" else char)
        elif char in "'\"":
            flush_part()
            quote, value = char, []
            index += 1
            while index < len(source) and source[index] != quote:
                char = source[index]
                if quote == '"' and char == "\\" and index + 1 < len(source) and source[index + 1] in '\\"$':
                    if value:
                        parts.append(Part("".join(value), True, False))
                        value.clear()
                    parts.append(Part(source[index + 1]))
                    index += 2
                    continue
                if quote == '"' and (char == "`" or source[index : index + 2] == "$("):
                    raise syntax("command substitution is not supported")
                value.append(char)
                index += 1
            if index == len(source):
                raise syntax("unterminated quote")
            parts.append(Part("".join(value), quote == '"', False))
        elif char == "\\":
            flush_part()
            index += 1
            if index == len(source):
                raise syntax("trailing escape")
            if source[index] != "\n":
                parts.append(Part(source[index]))
        elif char in "()`#" or source[index : index + 2] == "$(":
            raise syntax("unsupported shell syntax")
        else:
            buffer.append(char)
        index += 1
    flush_word()
    return tokens


@dataclass(frozen=True)
class Command:
    words: tuple[Word, ...]
    input: Word | None = None
    output: tuple[str, Word] | None = None


@dataclass(frozen=True)
class Pipeline:
    commands: tuple[Command, ...]


@dataclass(frozen=True)
class For:
    name: str
    values: tuple[Word, ...]
    body: tuple


@dataclass(frozen=True)
class Control:
    kind: str


class Parser:
    def parse(self, source):
        return _Parser(lex(source)).program()


class _Parser:
    def __init__(self, tokens):
        self.tokens, self.position = tokens, 0

    def peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def pop(self):
        token = self.peek()
        if token is None:
            raise syntax("unexpected end of command")
        self.position += 1
        return token

    def keyword(self, word):
        token = self.peek()
        return isinstance(token, Word) and token.text == word and not token.dynamic and all(p.glob for p in token.parts)

    def expect(self, value):
        token = self.pop()
        if (token.text if isinstance(token, Word) else token) != value:
            raise syntax(f"expected {value}")

    def program(self, nested=False):
        entries, connector = [], ";"
        while self.peek() == ";":
            self.pop()
        while self.peek() is not None and not (nested and self.keyword("done")):
            entries.append((connector, self.node()))
            token = self.peek()
            if token in ("&&", "||", ";"):
                connector = self.pop()
                if connector == ";":
                    while self.peek() == ";":
                        self.pop()
                elif self.peek() is None or self.peek() == ";" or nested and self.keyword("done"):
                    raise syntax("missing command after short circuit operator")
            elif token is not None:
                raise syntax("expected a command separator")
        if not entries:
            raise syntax("empty command list")
        return tuple(entries)

    def node(self):
        if self.keyword("for"):
            self.pop()
            name = self.pop()
            if not isinstance(name, Word) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name.text):
                raise syntax("invalid loop variable")
            self.expect("in")
            values = []
            while isinstance(self.peek(), Word):
                values.append(self.pop())
            self.expect(";")
            while self.peek() == ";":
                self.pop()
            self.expect("do")
            body = self.program(nested=True)
            self.expect("done")
            return For(name.text, tuple(values), body)
        if self.keyword("break") or self.keyword("continue"):
            return Control(self.pop().text)
        commands = [self.command()]
        while self.peek() == "|":
            self.pop()
            commands.append(self.command())
        if any(command.input is not None for command in commands[1:]) or any(
            command.output is not None for command in commands[:-1]
        ):
            raise syntax("redirection is only allowed at the ends of a pipeline")
        return Pipeline(tuple(commands))

    def command(self):
        words, source, target = [], None, None
        while self.peek() is not None and self.peek() not in (";", "&&", "||", "|"):
            token = self.pop()
            if token in ("<", ">", ">>"):
                path = self.pop()
                if not isinstance(path, Word):
                    raise syntax("redirection requires one path")
                if token == "<":
                    if source is not None:
                        raise syntax("duplicate input redirection")
                    source = path
                else:
                    if target is not None:
                        raise syntax("duplicate output redirection")
                    target = token, path
            elif isinstance(token, Word):
                words.append(token)
            else:
                raise syntax("invalid command token")
        if not words:
            raise syntax("missing command")
        if words[0].text in ("if", "while", "function", "do", "done", "in") or "=" in words[0].text:
            raise syntax("unsupported control syntax")
        return Command(tuple(words), source, target)


@dataclass(frozen=True)
class RemePathPattern:
    root: RemePath
    matchers: tuple[str, ...]

    @classmethod
    def parse(cls, raw):
        if not raw.startswith("remefs://") or "#" in raw or "\\" in raw:
            raise FileSystemError("invalid_path", "glob requires a remefs URI")
        tail = raw[9:]
        root = RemePath()
        prefix, matchers, dynamic = [], [], False
        for segment in tail.split("/") if tail else ():
            decoded = decode_part(segment)
            if "**" in segment:
                raise FileSystemError("invalid_path", "recursive shell glob is unsupported; use find or rg")
            dynamic |= any(char in segment for char in "*?[")
            if not dynamic:
                prefix.append(decoded)
            pieces = re.split(r"((?:%[0-9a-fA-F]{2})+)", segment)
            matchers.append(
                "".join(
                    (
                        literal_glob(unquote(piece, encoding="utf-8", errors="strict"))
                        if piece.startswith("%")
                        else piece
                    )
                    for piece in pieces
                    if piece
                )
            )
        return cls(root.join(tuple(prefix)), tuple(matchers))

    def matches(self, path):
        return len(path.parts) == len(self.matchers) and all(
            fnmatch.fnmatchcase(part, matcher) for part, matcher in zip(path.parts, self.matchers)
        )


async def expand_pattern(raw, files):
    pattern = RemePathPattern.parse(raw)
    depth = len(pattern.matchers) - len(pattern.root.parts)
    return sorted(
        [str(info.path) async for info in files.walk(pattern.root, maxdepth=depth) if pattern.matches(info.path)]
    )
