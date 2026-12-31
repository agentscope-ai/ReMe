use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
pub(crate) fn parse_set(input: &[u8]) -> RemeResult<Vec<u8>> {
    let mut result = Vec::new();
    let mut i = 0;
    fn escaped(input: &[u8], i: &mut usize) -> RemeResult<u8> {
        let b = *input
            .get(*i)
            .ok_or_else(|| RemeError::config("incomplete tr escape"))?;
        *i += 1;
        if b != b'\\' {
            return Ok(b);
        }
        let b = *input
            .get(*i)
            .ok_or_else(|| RemeError::config("incomplete tr escape"))?;
        *i += 1;
        Ok(match b {
            b'n' => b'\n',
            b't' => b'\t',
            b'r' => b'\r',
            b'\\' => b'\\',
            b'0'..=b'7' => {
                let mut n = (b - b'0') as u16;
                for _ in 0..2 {
                    if let Some(&digit) = input.get(*i).filter(|b| (b'0'..=b'7').contains(b)) {
                        n = n * 8 + (digit - b'0') as u16;
                        *i += 1;
                    } else {
                        break;
                    }
                }
                u8::try_from(n).map_err(|_| RemeError::config("tr escape exceeds one byte"))?
            }
            _ => return Err(RemeError::config("unsupported tr escape")),
        })
    }
    while i < input.len() {
        if input[i..].starts_with(b"[:") {
            let end = input[i + 2..]
                .windows(2)
                .position(|w| w == b":]")
                .ok_or_else(|| RemeError::config("unclosed tr class"))?
                + i
                + 2;
            let name = &input[i + 2..end];
            let mut matched = false;
            for b in 0..=255u8 {
                let yes = match name {
                    b"lower" => b.is_ascii_lowercase(),
                    b"upper" => b.is_ascii_uppercase(),
                    b"alpha" => b.is_ascii_alphabetic(),
                    b"alnum" => b.is_ascii_alphanumeric(),
                    b"digit" => b.is_ascii_digit(),
                    b"xdigit" => b.is_ascii_hexdigit(),
                    b"space" => matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c),
                    b"blank" => matches!(b, b' ' | b'\t'),
                    b"punct" => b.is_ascii_punctuation(),
                    b"cntrl" => b.is_ascii_control(),
                    b"print" => b.is_ascii_graphic() || b == b' ',
                    b"graph" => b.is_ascii_graphic(),
                    _ => return Err(RemeError::config("unsupported tr ASCII class")),
                };
                if yes {
                    matched = true;
                    result.push(b)
                }
            }
            if !matched {
                return Err(RemeError::config("empty tr class"));
            }
            i = end + 2;
            continue;
        }
        let start = escaped(input, &mut i)?;
        if i + 1 < input.len() && input[i] == b'-' {
            i += 1;
            let end = escaped(input, &mut i)?;
            if end < start {
                return Err(RemeError::config("reversed tr range"));
            }
            result.extend(start..=end);
        } else {
            result.push(start)
        }
        if result.len() > 65536 {
            return Err(RemeError::limit("tr set"));
        }
    }
    Ok(result)
}
struct Tr {
    mapping: [u8; 256],
    deleted: [bool; 256],
    squeeze: [bool; 256],
    previous: Option<u8>,
}
pub(crate) fn create(
    configuration: RemeTrConfig,
    _: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    let mut first = parse_set(&configuration.set1.0)?;
    let second = parse_set(&configuration.set2.0)?;
    if first.is_empty() {
        return Err(RemeError::config("tr SET1 must not be empty"));
    }
    if configuration.complement {
        first = (0..=255).filter(|b| !first.contains(b)).collect()
    }
    if !configuration.delete && !configuration.squeeze && second.is_empty() {
        return Err(RemeError::config("tr translation needs SET2"));
    }
    if configuration.delete && !configuration.squeeze && !second.is_empty() {
        return Err(RemeError::config("tr -d does not take SET2"));
    }
    let mut operation = Tr {
        mapping: std::array::from_fn(|i| i as u8),
        deleted: [false; 256],
        squeeze: [false; 256],
        previous: None,
    };
    if configuration.delete {
        for &b in &first {
            operation.deleted[b as usize] = true
        }
    } else if let Some(&last) = second.last() {
        for (index, &b) in first.iter().enumerate() {
            operation.mapping[b as usize] = second.get(index).copied().unwrap_or(last);
        }
    }
    if configuration.squeeze {
        let set = if second.is_empty() { &first } else { &second };
        for &b in set {
            operation.squeeze[b as usize] = true
        }
    }
    Ok(Box::new(operation))
}
impl Operator for Tr {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        let mut output = Vec::with_capacity(input.len());
        for &b in input {
            if self.deleted[b as usize] {
                continue;
            }
            let b = self.mapping[b as usize];
            if self.previous != Some(b) || !self.squeeze[b as usize] {
                output.push(b)
            }
            self.previous = Some(b);
        }
        context.emit(&output)?;
        Ok(input.len())
    }
}
