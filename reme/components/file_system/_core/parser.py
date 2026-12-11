"""Immutable AST for pipelines, short circuit lists, and bounded for loops."""

import re
from dataclasses import dataclass

from .lexer import Word, lex, syntax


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
