use crate::{api::*, ops::search::Matcher, runtime::operation::OperationContext};
use std::sync::Arc;
pub(crate) enum Address {
    Line(u64),
    Last,
    Pattern(Arc<Matcher>),
}
pub(crate) enum Replacement {
    Literal(Vec<u8>),
    Capture(usize),
}
pub(crate) enum Command {
    Print,
    LineNumber,
    Group(usize),
    Delete,
    Quit,
    Substitute {
        matcher: Arc<Matcher>,
        replacement: Arc<Vec<Replacement>>,
        global: bool,
    },
}
pub(crate) struct Instruction {
    pub start: Option<Address>,
    pub end: Option<Address>,
    pub active: bool,
    pub command: Command,
}
struct Parser<'a> {
    source: &'a [u8],
    position: usize,
    context: &'a OperationContext,
}
impl Parser<'_> {
    fn whitespace(&mut self) {
        while self
            .source
            .get(self.position)
            .is_some_and(|b| *b == b' ' || *b == b'\t')
        {
            self.position += 1
        }
    }
    fn separators(&mut self) {
        while self
            .source
            .get(self.position)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b';')
        {
            self.position += 1
        }
    }
    fn delimited(&mut self, delimiter: u8, pattern: bool) -> RemeResult<Vec<u8>> {
        let mut output = Vec::new();
        while let Some(&byte) = self.source.get(self.position) {
            self.position += 1;
            if byte == delimiter {
                return Ok(output);
            }
            if byte == b'\\' {
                let next = *self
                    .source
                    .get(self.position)
                    .ok_or_else(|| RemeError::config("incomplete sed escape"))?;
                self.position += 1;
                if pattern && next == delimiter {
                    output.extend_from_slice(regex::escape(&(next as char).to_string()).as_bytes())
                } else {
                    output.push(b'\\');
                    output.push(next)
                }
            } else {
                output.push(byte)
            }
        }
        Err(RemeError::config("unclosed sed delimiter"))
    }
    fn address(&mut self) -> RemeResult<Option<Address>> {
        self.whitespace();
        if self.source.get(self.position) == Some(&b'/') {
            self.position += 1;
            let pattern = self.delimited(b'/', true)?;
            let pattern = std::str::from_utf8(&pattern)
                .map_err(|_| RemeError::config("invalid sed pattern"))?;
            return Ok(Some(Address::Pattern(Arc::new(Matcher::new(
                pattern,
                false,
                false,
                self.context,
            )?))));
        }
        if self.source.get(self.position) == Some(&b'$') {
            self.position += 1;
            return Ok(Some(Address::Last));
        }
        let start = self.position;
        while self
            .source
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1
        }
        if start == self.position {
            return Ok(None);
        }
        let line = std::str::from_utf8(&self.source[start..self.position])
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| RemeError::config("sed line addresses are positive integers"))?;
        Ok(Some(Address::Line(line)))
    }
    fn instruction(&mut self) -> RemeResult<Instruction> {
        let start = self.address()?;
        self.whitespace();
        let end = if self.source.get(self.position) == Some(&b',') {
            self.position += 1;
            Some(
                self.address()?
                    .ok_or_else(|| RemeError::config("missing sed range end"))?,
            )
        } else {
            None
        };
        if matches!((&start,&end),(Some(Address::Line(a)),Some(Address::Line(b))) if b<a) {
            return Err(RemeError::config("reversed sed line range"));
        }
        self.whitespace();
        let code = *self
            .source
            .get(self.position)
            .ok_or_else(|| RemeError::config("missing sed command"))?;
        self.position += 1;
        let command = match code {
            b'p' => Command::Print,
            b'=' => Command::LineNumber,
            b'{' => Command::Group(0),
            b'd' => Command::Delete,
            b'q' => Command::Quit,
            b's' => {
                let delimiter = *self
                    .source
                    .get(self.position)
                    .filter(|b| b.is_ascii_punctuation() && **b != b'\\')
                    .ok_or_else(|| {
                        RemeError::config("sed substitution requires a punctuation delimiter")
                    })?;
                self.position += 1;
                let pattern = self.delimited(delimiter, true)?;
                let replacement = self.delimited(delimiter, false)?;
                let pattern = std::str::from_utf8(&pattern)
                    .map_err(|_| RemeError::config("invalid sed pattern"))?;
                let matcher = Arc::new(Matcher::new(pattern, false, false, self.context)?);
                let replacement = Arc::new(replacements(
                    &replacement,
                    delimiter,
                    matcher.regex().captures_len(),
                )?);
                let global = self.source.get(self.position) == Some(&b'g');
                if global {
                    self.position += 1
                }
                Command::Substitute {
                    matcher,
                    replacement,
                    global,
                }
            }
            _ => return Err(RemeError::config("unsupported sed command")),
        };
        self.whitespace();
        if !matches!(command, Command::Group(_))
            && self
                .source
                .get(self.position)
                .is_some_and(|b| !matches!(b, b';' | b'\n' | b'\r' | b'}'))
        {
            return Err(RemeError::config("unsupported sed command suffix"));
        }
        Ok(Instruction {
            start,
            end,
            active: false,
            command,
        })
    }
}
fn replacements(input: &[u8], delimiter: u8, captures: usize) -> RemeResult<Vec<Replacement>> {
    let mut output = Vec::new();
    let mut literal = Vec::new();
    let mut i = 0;
    while i < input.len() {
        let byte = input[i];
        i += 1;
        if byte == b'&' {
            if !literal.is_empty() {
                output.push(Replacement::Literal(std::mem::take(&mut literal)))
            }
            output.push(Replacement::Capture(0));
        } else if byte == b'\\' {
            let next = *input
                .get(i)
                .ok_or_else(|| RemeError::config("incomplete sed replacement escape"))?;
            i += 1;
            if next.is_ascii_digit() {
                let group = (next - b'0') as usize;
                if group >= captures {
                    return Err(RemeError::config("undefined sed capture group"));
                }
                if !literal.is_empty() {
                    output.push(Replacement::Literal(std::mem::take(&mut literal)))
                }
                output.push(Replacement::Capture(group));
            } else {
                literal.push(match next {
                    b'n' => b'\n',
                    b't' => b'\t',
                    b'r' => b'\r',
                    b'\\' => b'\\',
                    b'&' => b'&',
                    b if b == delimiter => b,
                    _ => return Err(RemeError::config("unsupported sed replacement escape")),
                });
            }
        } else {
            literal.push(byte)
        }
    }
    if !literal.is_empty() {
        output.push(Replacement::Literal(literal))
    }
    Ok(output)
}
pub(crate) fn compile(
    scripts: &[String],
    context: &OperationContext,
) -> RemeResult<Vec<Instruction>> {
    if scripts
        .iter()
        .try_fold(0usize, |n, s| n.checked_add(s.len()))
        .is_none_or(|n| n > context.limits.max_program_bytes)
    {
        return Err(RemeError::limit("sed program bytes"));
    }
    let mut program: Vec<Instruction> = Vec::new();
    let mut groups: Vec<usize> = Vec::new();
    for script in scripts {
        let mut parser = Parser {
            source: script.as_bytes(),
            position: 0,
            context,
        };
        parser.separators();
        while parser.position < parser.source.len() {
            if parser.source[parser.position] == b'}' {
                let start = groups
                    .pop()
                    .ok_or_else(|| RemeError::config("unexpected sed group end"))?;
                program[start].command = Command::Group(program.len());
                parser.position += 1;
                parser.separators();
                continue;
            }
            if program.len() >= context.limits.max_program_instructions {
                return Err(RemeError::limit("sed instructions"));
            }
            let instruction = parser.instruction()?;
            if matches!(instruction.command, Command::Group(_)) {
                groups.push(program.len());
            }
            program.push(instruction);
            parser.separators();
        }
    }
    if !groups.is_empty() {
        return Err(RemeError::config("unterminated sed group"));
    }
    Ok(program)
}
