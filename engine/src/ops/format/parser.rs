use crate::api::*;
pub(crate) enum FormatSyntax {
    Shell,
    Decoded,
}
#[derive(Clone)]
pub(crate) enum RemeFormatPart {
    Literal(Vec<u8>),
    Conversion {
        kind: u8,
        width: usize,
        precision: Option<usize>,
        left: bool,
        zero: bool,
        plus: bool,
    },
}
pub(crate) fn compile(
    format: &str,
    limits: &RemeOperationLimits,
    syntax: FormatSyntax,
) -> RemeResult<Vec<RemeFormatPart>> {
    if format.len() > limits.max_program_bytes {
        return Err(RemeError::limit("format program"));
    }
    let input = format.as_bytes();
    let mut parts = Vec::new();
    let mut literal = Vec::new();
    let mut i = 0;
    while i < input.len() {
        let byte = input[i];
        i += 1;
        if byte == b'\\' && matches!(syntax, FormatSyntax::Shell) {
            let b = *input
                .get(i)
                .ok_or_else(|| RemeError::config("incomplete printf escape"))?;
            i += 1;
            match b {
                b'n' => literal.push(b'\n'),
                b't' => literal.push(b'\t'),
                b'r' => literal.push(b'\r'),
                b'\\' => literal.push(b'\\'),
                b'0' => literal.push(0),
                _ => return Err(RemeError::config("unsupported printf escape")),
            }
        } else if byte == b'%' {
            if input.get(i) == Some(&b'%') {
                i += 1;
                literal.push(b'%');
                continue;
            }
            if !literal.is_empty() {
                parts.push(RemeFormatPart::Literal(std::mem::take(&mut literal)))
            }
            let (mut left, mut zero, mut plus) = (false, false, false);
            while let Some(&b) = input.get(i) {
                match b {
                    b'-' => left = true,
                    b'0' => zero = true,
                    b'+' => plus = true,
                    _ => break,
                }
                i += 1;
            }
            let start = i;
            while input.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1
            }
            let width = if i == start {
                0
            } else {
                format[start..i]
                    .parse()
                    .map_err(|_| RemeError::config("invalid format width"))?
            };
            let precision = if input.get(i) == Some(&b'.') {
                i += 1;
                let start = i;
                while input.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1
                }
                Some(if i == start {
                    0
                } else {
                    format[start..i]
                        .parse()
                        .map_err(|_| RemeError::config("invalid format precision"))?
                })
            } else {
                None
            };
            if width > limits.max_format_width
                || precision.is_some_and(|p| p > limits.max_format_width)
            {
                return Err(RemeError::limit("format width"));
            }
            let kind = *input
                .get(i)
                .ok_or_else(|| RemeError::config("incomplete printf conversion"))?;
            i += 1;
            if !matches!(kind, b's' | b'd' | b'i' | b'f') {
                return Err(RemeError::config("unsupported printf conversion"));
            }
            parts.push(RemeFormatPart::Conversion {
                kind,
                width,
                precision,
                left,
                zero,
                plus,
            });
        } else {
            literal.push(byte)
        }
        if parts.len() > limits.max_program_instructions {
            return Err(RemeError::limit("format instructions"));
        }
    }
    if !literal.is_empty() {
        parts.push(RemeFormatPart::Literal(literal))
    }
    Ok(parts)
}
