"""Grammar for the restricted, invocation-local shell."""

import re
from dataclasses import dataclass, replace
from typing import Literal

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.shell import command_name

from .words import DYNAMIC, HereDocument, Lexer, Part, Word, syntax

Stderr = Literal["discard", "discard_after_output", "stdout", "original"] | None
_OUTPUT_OPERATORS = (">", ">>", ">|", "2>", "2>&1")


def argument_error(message):
    return FileSystemError("invalid_arguments", message)


def integer(value, *, minimum=0):
    # Preflight needs a valid plan. Execution reparses the actual numeric value.
    if value == DYNAMIC:
        return max(1, minimum or 0)
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise argument_error(f"expected an integer: {value}") from exc
    if minimum is not None and result < minimum:
        raise argument_error(f"integer must be >= {minimum}")
    return result


@dataclass(frozen=True, kw_only=True)
class Redirectable:
    output: tuple[str, Word] | None = None
    stderr: Stderr = None


@dataclass(frozen=True)
class Command(Redirectable):
    words: tuple[Word, ...]
    input: Word | HereDocument | bytes | None = None


@dataclass(frozen=True)
class Noclobber(Redirectable):
    enabled: bool


@dataclass(frozen=True)
class For(Redirectable):
    name: str
    values: tuple[Word, ...]
    body: tuple


@dataclass(frozen=True)
class If(Redirectable):
    branches: tuple[tuple[tuple, tuple], ...]
    otherwise: tuple


@dataclass(frozen=True)
class Assignment:
    name: str
    value: Word


@dataclass(frozen=True)
class Control:
    kind: str


@dataclass(frozen=True)
class Pipeline:
    commands: tuple[Command | Noclobber | For | If, ...]


class Parser:
    def parse(self, source, *, max_depth=4):
        if "\0" in source:
            raise syntax("shell source cannot contain NUL")

        def parse_tokens(tokens):
            return _Parser(tokens).program()

        return Lexer(source, parse_tokens, min(max_depth, 32)).program()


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

    def keyword(self, *names):
        token = self.peek()
        return isinstance(token, Word) and token.text in names and all(part.glob for part in token.parts)

    def expect(self, word):
        if not self.keyword(word):
            raise syntax(f"expected {word}")
        self.pop()

    def separators(self):
        while self.peek() == ";":
            self.pop()

    def program(self, stops=(), depth=0):
        if depth > 32:
            raise syntax("shell block nesting limit exceeded")
        entries, connector = [], ";"
        self.separators()
        while self.peek() is not None and not self.keyword(*stops):
            entries.append((connector, self.node(depth)))
            token = self.peek()
            if token in ("&&", "||", ";"):
                connector = self.pop()
                if connector == ";":
                    self.separators()
                elif self.peek() is None or self.peek() == ";" or self.keyword(*stops):
                    raise syntax("missing command after short circuit operator")
            elif token is not None:
                raise syntax("expected a command separator")
        if not entries:
            raise syntax("empty command list")
        return tuple(entries)

    def loop(self, depth):
        self.expect("for")
        name = self.pop()
        if not isinstance(name, Word) or name.dynamic or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name.text):
            raise syntax("invalid loop variable")
        self.expect("in")
        values = []
        while isinstance(self.peek(), Word):
            values.append(self.pop())
        if self.pop() != ";":
            raise syntax("expected separator before do")
        self.separators()
        self.expect("do")
        body = self.program(("done",), depth + 1)
        self.expect("done")
        return For(name.text, tuple(values), body)

    def conditional(self, depth):
        branches = []
        while self.keyword("if", "elif"):
            self.pop()
            condition = self.program(("then",), depth + 1)
            self.expect("then")
            body = self.program(("elif", "else", "fi"), depth + 1)
            branches.append((condition, body))
        otherwise = ()
        if self.keyword("else"):
            self.pop()
            otherwise = self.program(("fi",), depth + 1)
        self.expect("fi")
        return If(tuple(branches), otherwise)

    def node(self, depth):
        if self.keyword("break", "continue"):
            return Control(self.pop().text)
        if self.keyword("for"):
            first = self.loop(depth)
        elif self.keyword("if"):
            first = self.conditional(depth)
        else:
            first = self.command()
            if isinstance(first, Assignment):
                return first
        if not isinstance(first, (Command, Noclobber)):
            while self.peek() in _OUTPUT_OPERATORS:
                first = self.redirect(first, self.pop())
            if self.peek() != "|" and first.output is None and first.stderr is None:
                return first
        commands = [first]
        while self.peek() == "|":
            self.pop()
            command = self.command()
            if not isinstance(command, Command) or command.input is not None:
                raise syntax("expected a command reading the pipeline")
            commands.append(command)
        if any(command.output is not None for command in commands[:-1]):
            raise syntax("output redirection is only allowed at the end of a pipeline")
        return Pipeline(tuple(commands))

    def redirect(self, node, token):
        if token in (">", ">>", ">|"):
            if node.output is not None:
                raise syntax("duplicate output redirection")
            return replace(node, output=(token, self.path()))
        if node.stderr is not None:
            raise syntax("duplicate stderr redirection")
        if token == "2>&1":
            # Duplication captures fd 1 before a possible later >file.
            return replace(node, stderr="stdout" if node.output else "original")
        sink = self.path()
        if sink.dynamic or sink.text != "/dev/null":
            raise syntax("expected 2>/dev/null or 2>&1")
        return replace(node, stderr="discard_after_output" if node.output else "discard")

    def command(self):
        words, source = [], None
        command = Command(())
        while self.peek() is not None and self.peek() not in (";", "&&", "||", "|"):
            token = self.pop()
            if isinstance(token, Word):
                words.append(token)
            elif isinstance(token, HereDocument) or token == "<":
                if source is not None:
                    raise syntax("duplicate input redirection")
                source = token if isinstance(token, HereDocument) else self.path()
            elif token in _OUTPUT_OPERATORS:
                command = self.redirect(command, token)
            else:
                raise syntax("invalid command token")
        if not words:
            raise syntax("missing command")
        first, *rest = words[0].parts
        if first.glob and (match := re.match(r"([A-Za-z_][A-Za-z_0-9]*)=", first.text)):
            if len(words) != 1 or source or command.output or command.stderr:
                raise syntax("expected a standalone variable assignment")
            value = replace(first, text=first.text[match.end() :])
            return Assignment(match[1], Word((value, *rest)))
        if words[0].text in ("if", "then", "else", "elif", "fi", "while", "function", "do", "done", "in"):
            raise syntax("unexpected control keyword")
        if words[0].text == "set" and not words[0].dynamic:
            if len(words) != 2 or words[1].dynamic or words[1].text not in ("-C", "+C") or source is not None:
                raise syntax("only set -C and set +C are supported")
            return Noclobber(words[1].text == "-C", output=command.output, stderr=command.stderr)
        # A literal here-document is another spelling of -c. Never interpret
        # pipe data, file contents, or command substitutions as Python source.
        if command_name(words[0].text) == "python" and isinstance(source, HereDocument):
            if len(words) == 1 or len(words) == 2 and words[1].text == "-":
                if source.body.dynamic:
                    raise syntax("Python code must be static. Quote the delimiter, e.g. <<'PY'")
                words = [words[0], Word((Part("-c"),)), source.body]
                source = None
        return replace(command, words=tuple(words), input=source)

    def path(self):
        token = self.pop()
        if not isinstance(token, Word):
            raise syntax("redirection requires one path")
        return token
