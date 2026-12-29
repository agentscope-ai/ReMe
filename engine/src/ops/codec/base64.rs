use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
use base64::{Engine, engine::general_purpose::STANDARD};
struct Base64 {
    configuration: RemeBase64Config,
    held: Vec<u8>,
    column: usize,
    padded: bool,
}
pub(crate) fn create(
    configuration: RemeBase64Config,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.wrap_columns > context.limits.max_format_width {
        return Err(RemeError::limit("base64 width"));
    }
    Ok(Box::new(Base64 {
        configuration,
        held: Vec::with_capacity(4),
        column: 0,
        padded: false,
    }))
}
impl Base64 {
    fn encoded(&mut self, bytes: &[u8], context: &mut OperationContext) -> RemeResult<()> {
        let width = self.configuration.wrap_columns;
        if width == 0 {
            return context.emit(bytes);
        }
        let mut output = Vec::with_capacity(bytes.len() + bytes.len() / width + 1);
        let mut remaining = bytes;
        while !remaining.is_empty() {
            let n = remaining.len().min(width - self.column);
            output.extend_from_slice(&remaining[..n]);
            remaining = &remaining[n..];
            self.column += n;
            if self.column == width {
                output.push(b'\n');
                self.column = 0;
            }
        }
        context.emit(&output)
    }
}
impl Operator for Base64 {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        if self.configuration.decode {
            let mut clean = Vec::with_capacity(self.held.len() + input.len());
            clean.append(&mut self.held);
            clean.extend(input.iter().copied().filter(|b| !b.is_ascii_whitespace()));
            let aligned = clean.len() / 4 * 4;
            if self.padded && !clean.is_empty() {
                return Err(RemeError::config("base64 data follows padding"));
            }
            if aligned > 0 {
                let decoded = STANDARD
                    .decode(&clean[..aligned])
                    .map_err(|_| RemeError::config("invalid base64 input"))?;
                self.padded = clean[aligned - 1] == b'=';
                if self.padded && aligned < clean.len() {
                    return Err(RemeError::config("base64 data follows padding"));
                }
                context.emit(&decoded)?;
            }
            self.held.extend_from_slice(&clean[aligned..]);
        } else {
            let mut offset = 0;
            if !self.held.is_empty() {
                let n = (3 - self.held.len()).min(input.len());
                self.held.extend_from_slice(&input[..n]);
                offset = n;
                if self.held.len() == 3 {
                    let encoded = STANDARD.encode(&self.held);
                    self.held.clear();
                    self.encoded(encoded.as_bytes(), context)?
                }
            }
            let aligned = (input.len() - offset) / 3 * 3;
            if aligned > 0 {
                let encoded = STANDARD.encode(&input[offset..offset + aligned]);
                self.encoded(encoded.as_bytes(), context)?;
                offset += aligned
            }
            self.held.extend_from_slice(&input[offset..]);
        }
        Ok(input.len())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.configuration.decode {
            if !self.held.is_empty() {
                return Err(RemeError::config("incomplete base64 quartet"));
            }
        } else {
            if !self.held.is_empty() {
                let encoded = STANDARD.encode(&self.held);
                self.held.clear();
                self.encoded(encoded.as_bytes(), context)?
            }
            if self.column > 0 {
                context.emit(b"\n")?
            }
        }
        Ok(())
    }
}
