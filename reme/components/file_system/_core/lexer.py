"""Small quote-aware lexer. Tokens never invoke a host shell."""

import re
from dataclasses import dataclass

from ....schema.file_system import FileSystemError

VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z_0-9]*)\}|([A-Za-z_][A-Za-z_0-9]*))")


def syntax(message):
    return FileSystemError("shell_syntax", message)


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
