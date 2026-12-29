//! Small lexer shared by ReMe's embedded data languages, never by the shell.
use crate::api::*;
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Token {
    Identifier(String),
    Field(String),
    Number(String),
    String(String),
    Pattern(String),
    Symbol(String),
    End,
}
impl Token {
    pub fn symbol(&self, value: &str) -> bool {
        matches!(self,Self::Symbol(s) if s==value)
    }
}
pub(crate) fn lex(
    source: &str,
    allow_patterns: bool,
    limits: &RemeOperationLimits,
) -> RemeResult<Vec<Token>> {
    if source.len() > limits.max_program_bytes {
        return Err(RemeError::limit("program bytes"));
    }
    let input = source.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    let mut operand = true;
    while i < input.len() {
        let byte = input[i];
        if byte == b' ' || byte == b'\t' || byte == b'\r' {
            i += 1;
            continue;
        }
        if byte == b'\n' {
            if allow_patterns {
                tokens.push(Token::Symbol(";".into()));
                operand = true;
            }
            i += 1;
            continue;
        }
        if byte == b'#' && allow_patterns {
            while i < input.len() && input[i] != b'\n' {
                i += 1
            }
            continue;
        }
        let quoted_field = !allow_patterns && byte == b'.' && input.get(i + 1) == Some(&b'"');
        let token = if byte == b'"' || quoted_field {
            if quoted_field {
                i += 1;
            }
            let start = i;
            i += 1;
            while i < input.len() {
                if input[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if input[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let text = source
                .get(start..i)
                .ok_or_else(|| RemeError::config("incomplete language string"))?;
            let text = serde_json::from_str(text)
                .map_err(|e| RemeError::config(format!("invalid program string: {e}")))?;
            if quoted_field {
                Token::Field(text)
            } else {
                Token::String(text)
            }
        } else if byte.is_ascii_digit() {
            let start = i;
            i += 1;
            while input.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1
            }
            if input.get(i) == Some(&b'.') && input.get(i + 1).is_some_and(u8::is_ascii_digit) {
                i += 1;
                while input.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1
                }
            }
            if input.get(i).is_some_and(|b| *b == b'e' || *b == b'E') {
                i += 1;
                if input.get(i).is_some_and(|b| *b == b'+' || *b == b'-') {
                    i += 1
                }
                let digits = i;
                while input.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1
                }
                if digits == i {
                    return Err(RemeError::config("invalid numeric exponent"));
                }
            }
            if i - start > limits.max_numeric_digits {
                return Err(RemeError::limit("numeric literal"));
            }
            Token::Number(source[start..i].into())
        } else if (byte.is_ascii_alphabetic() || byte == b'_')
            || (!allow_patterns
                && byte == b'.'
                && input
                    .get(i + 1)
                    .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_'))
        {
            let field = byte == b'.';
            if field {
                i += 1;
            }
            let start = i;
            i += 1;
            while input
                .get(i)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            {
                i += 1
            }
            if i - start > 256 {
                return Err(RemeError::limit("program identifier"));
            }
            if field {
                Token::Field(source[start..i].into())
            } else {
                Token::Identifier(source[start..i].into())
            }
        } else if byte == b'/' && allow_patterns && operand && input.get(i + 1) != Some(&b'=') {
            i += 1;
            let mut pattern = Vec::new();
            let mut closed = false;
            while i < input.len() {
                let byte = input[i];
                i += 1;
                if byte == b'/' {
                    closed = true;
                    break;
                }
                if byte == b'\\' {
                    let next = *input
                        .get(i)
                        .ok_or_else(|| RemeError::config("incomplete regex literal"))?;
                    i += 1;
                    if next == b'/' {
                        pattern.push(b'/')
                    } else {
                        pattern.push(b'\\');
                        pattern.push(next)
                    }
                } else {
                    pattern.push(byte)
                }
            }
            if !closed {
                return Err(RemeError::config("unclosed regex literal"));
            }
            Token::Pattern(
                String::from_utf8(pattern).map_err(|_| RemeError::config("invalid regex text"))?,
            )
        } else {
            let next = input
                .get(i..i + 2)
                .and_then(|s| std::str::from_utf8(s).ok())
                .filter(|s| {
                    [
                        "++", "--", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=",
                        "%=", "!~", "//", "..",
                    ]
                    .contains(s)
                });
            if let Some(next) = next {
                i += 2;
                Token::Symbol(next.into())
            } else if byte.is_ascii() {
                i += 1;
                Token::Symbol((byte as char).to_string())
            } else {
                return Err(RemeError::config(
                    "identifiers and operators must be ASCII; quote Unicode text",
                ));
            }
        };
        operand = match &token {
            Token::Identifier(s) => {
                matches!(s.as_str(), "print" | "printf" | "return" | "in" | "else")
            }
            Token::Field(_) | Token::Number(_) | Token::String(_) | Token::Pattern(_) => false,
            Token::Symbol(s) => !matches!(s.as_str(), ")" | "]" | "++" | "--"),
            Token::End => true,
        };
        if tokens.len() >= limits.max_program_instructions.saturating_mul(8) {
            return Err(RemeError::limit("program tokens"));
        }
        tokens.push(token);
    }
    tokens.push(Token::End);
    Ok(tokens)
}
pub(crate) struct Cursor {
    pub tokens: Vec<Token>,
    pub position: usize,
    pub depth: usize,
    pub nodes: usize,
    pub limits: RemeOperationLimits,
}
impl Cursor {
    pub fn new(tokens: Vec<Token>, limits: &RemeOperationLimits) -> Self {
        Self {
            tokens,
            position: 0,
            depth: 0,
            nodes: 0,
            limits: limits.clone(),
        }
    }
    pub fn peek(&self) -> &Token {
        self.tokens.get(self.position).unwrap_or(&Token::End)
    }
    pub fn next(&mut self) -> Token {
        let value = self.peek().clone();
        if !matches!(value, Token::End) {
            self.position += 1
        }
        value
    }
    pub fn eat(&mut self, symbol: &str) -> bool {
        if self.peek().symbol(symbol) {
            self.position += 1;
            true
        } else {
            false
        }
    }
    pub fn expect(&mut self, symbol: &str) -> RemeResult<()> {
        if self.eat(symbol) {
            Ok(())
        } else {
            Err(RemeError::config(format!(
                "expected {symbol} in ReMe program"
            )))
        }
    }
    pub fn identifier(&mut self) -> RemeResult<String> {
        match self.next() {
            Token::Identifier(s) => Ok(s),
            _ => Err(RemeError::config("expected program identifier")),
        }
    }
    pub fn enter(&mut self) -> RemeResult<()> {
        self.depth += 1;
        self.nodes += 1;
        if self.depth > self.limits.max_vm_stack
            || self.nodes > self.limits.max_program_instructions
        {
            return Err(RemeError::limit("program syntax"));
        }
        Ok(())
    }
    pub fn leave(&mut self) {
        self.depth -= 1
    }
}
