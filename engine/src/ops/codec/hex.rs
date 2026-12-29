use super::super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
struct Hex {
    configuration: RemeHexConfig,
    row: OwnedBytes,
    offset: u64,
    skipped: u64,
    read: u64,
}
pub(crate) fn create(
    configuration: RemeHexConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.columns == 0
        || configuration.columns > context.limits.max_format_width
        || !matches!(configuration.group, 1 | 2 | 4 | 8)
        || configuration.group > configuration.columns
    {
        return Err(RemeError::config("invalid xxd column or group width"));
    }
    if configuration.reverse {
        if configuration.skip != 0 || configuration.length.is_some() {
            return Err(RemeError::config(
                "xxd reverse does not accept input slicing",
            ));
        }
        if configuration.plain {
            return Ok(Box::new(PlainDecode { nibble: None }));
        }
        return RecordStream::boxed(Reverse { offset: 0 }, context);
    }
    let row = OwnedBytes::empty(&context.memory)?;
    if configuration.length == Some(0) {
        context.stop(RemeStopScope::Operation)
    }
    Ok(Box::new(Hex {
        offset: configuration.skip,
        configuration,
        row,
        skipped: 0,
        read: 0,
    }))
}
impl Hex {
    fn flush(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.row.bytes.is_empty() {
            return Ok(());
        }
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let plain = self.configuration.plain;
        let mut output = if plain {
            Vec::with_capacity(self.row.bytes.len() * 2 + 1)
        } else {
            format!("{:08x}: ", self.offset).into_bytes()
        };
        let prefix = output.len();
        for (i, &byte) in self.row.bytes.iter().enumerate() {
            if !plain && i > 0 && i % self.configuration.group == 0 {
                output.push(b' ');
            }
            output.extend_from_slice(&[DIGITS[(byte >> 4) as usize], DIGITS[(byte & 15) as usize]]);
        }
        if !plain {
            let columns = self.configuration.columns;
            let width = columns
                .checked_mul(2)
                .and_then(|n| n.checked_add((columns - 1) / self.configuration.group))
                .and_then(|n| n.checked_add(prefix + 2))
                .filter(|n| *n <= context.limits.max_output_bytes)
                .ok_or_else(|| RemeError::limit("hex row width"))?;
            context.emit(&output)?;
            let mut padding = width - output.len();
            const SPACES: [u8; 256] = [b' '; 256];
            while padding > 0 {
                let n = padding.min(SPACES.len());
                context.emit(&SPACES[..n])?;
                padding -= n;
            }
            output.clear();
            output.extend(self.row.bytes.iter().map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b
                } else {
                    b'.'
                }
            }));
        }
        output.push(b'\n');
        context.emit(&output)?;
        self.offset += self.row.bytes.len() as u64;
        self.row = OwnedBytes::empty(&context.memory)?;
        Ok(())
    }
}
impl Operator for Hex {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        let mut consumed = 0;
        if self.skipped < self.configuration.skip {
            let n = (self.configuration.skip - self.skipped).min(input.len() as u64) as usize;
            self.skipped += n as u64;
            consumed = n;
        }
        let mut n = (self.configuration.columns - self.row.bytes.len()).min(input.len() - consumed);
        if let Some(maximum) = self.configuration.length {
            n = n.min(maximum.saturating_sub(self.read) as usize)
        }
        self.row.append(&input[consumed..consumed + n])?;
        consumed += n;
        self.read += n as u64;
        if self.row.bytes.len() == self.configuration.columns {
            self.flush(context)?
        }
        if self
            .configuration
            .length
            .is_some_and(|limit| self.read >= limit)
        {
            context.stop(RemeStopScope::Operation)
        }
        Ok(consumed)
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.flush(context)
    }
}
fn nibble(byte: u8) -> RemeResult<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(RemeError::config("invalid hexadecimal input")),
    }
}
struct PlainDecode {
    nibble: Option<u8>,
}
impl Operator for PlainDecode {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        let mut output = Vec::with_capacity(input.len() / 2 + 1);
        for &byte in input {
            if byte.is_ascii_whitespace() {
                continue;
            }
            let value = nibble(byte)?;
            if let Some(high) = self.nibble.take() {
                output.push(high * 16 + value)
            } else {
                self.nibble = Some(value)
            }
        }
        context.emit(&output)?;
        Ok(input.len())
    }
    fn finish(&mut self, _: &mut OperationContext) -> RemeResult<()> {
        if self.nibble.is_some() {
            Err(RemeError::config("incomplete hexadecimal pair"))
        } else {
            Ok(())
        }
    }
}
struct Reverse {
    offset: u64,
}
impl RecordProcessor for Reverse {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        let bytes = content(&record.bytes);
        if bytes.is_empty() {
            return Ok(());
        }
        let colon = bytes
            .iter()
            .position(|b| *b == b':')
            .ok_or_else(|| RemeError::config("xxd row has no offset"))?;
        let offset = std::str::from_utf8(&bytes[..colon])
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim(), 16).ok())
            .ok_or_else(|| RemeError::config("invalid xxd offset"))?;
        if offset != self.offset {
            return Err(RemeError::config(
                "xxd reverse requires continuous offsets from zero",
            ));
        }
        let rest = bytes[colon + 1..]
            .strip_prefix(b" ")
            .unwrap_or(&bytes[colon + 1..]);
        let hex = &rest[..rest
            .windows(2)
            .position(|w| w == b"  ")
            .unwrap_or(rest.len())];
        let mut high = None;
        let mut output = Vec::new();
        for &byte in hex {
            if byte == b' ' {
                continue;
            }
            let value = nibble(byte)?;
            if let Some(first) = high.take() {
                output.push(first * 16 + value)
            } else {
                high = Some(value)
            }
        }
        if high.is_some() {
            return Err(RemeError::config("incomplete xxd byte"));
        }
        self.offset += output.len() as u64;
        context.emit(&output)
    }
}
